"""2次元 非圧縮性流体シミュレーター（粘性 + 障害物対応）

理論的背景
==========
非圧縮性ニュートン流体の運動は **Navier–Stokes 方程式** で記述されます。

    ∂u/∂t = -(u·∇)u - (1/ρ)∇p + ν∇²u + f      （運動量保存）
    ∇·u  = 0                                    （質量保存 / 非圧縮条件）

ここで
    u : 速度ベクトル場 (u, v)
    p : 圧力場
    ν : 動粘性係数 (viscosity)
    f : 外力（本シミュレータでは流入・重力など）

本実装は Jos Stam の "Stable Fluids" (1999) を踏襲し、各時間ステップを
以下の演算子に分解して安定に解きます。

    1. add_force : 外力 f の付加（流入・ダイ注入）
    2. diffuse   : 粘性項 ν∇²u を陰解法（拡散）で解く
    3. project   : 圧力補正により ∇·u = 0 を満たす（質量保存の射影）
    4. advect    : 移流項 (u·∇)u を Semi-Lagrangian 法で無条件安定に解く

障害物は「固体セル」マスクで表現し、各サブステップ後に固体内の速度を 0 に
固定することで、流れが障害物を迂回する様子を再現します。

計算効率
========
拡散・圧力ソルバ・移流のいずれも Python ループを排し、NumPy のスライス
演算でベクトル化しています（O(N²) を C レベルで一括処理）。
"""

from __future__ import annotations

import numpy as np


class FluidSimulator:
    """格子法による2次元 非圧縮性流体ソルバ。

    格子は (N+2) x (N+2)。外周1セルは境界条件用のゴーストセルです。
    実領域は [1..N, 1..N]。

    Parameters
    ----------
    n : int
        実領域の1辺の格子数（正方格子）。
    viscosity : float
        動粘性係数 ν。大きいほど「ねばい」流体になる。
    diffusion : float
        可視化用ダイ（染料）の拡散係数。
    dt : float
        時間刻み幅。Semi-Lagrangian なので大きめでも発散しない。
    iterations : int
        線形ソルバ（拡散・圧力）の反復回数。大きいほど高精度・低速。
    """

    def __init__(
        self,
        n: int = 128,
        viscosity: float = 1.0e-4,
        diffusion: float = 0.0,
        dt: float = 0.1,
        iterations: int = 20,
    ) -> None:
        if n < 4:
            raise ValueError("n は 4 以上にしてください")
        self.N = n
        self.visc = float(viscosity)
        self.diff = float(diffusion)
        self.dt = float(dt)
        self.iters = int(iterations)

        shape = (n + 2, n + 2)
        # 速度場（u: x方向, v: y方向）と作業バッファ
        self.u = np.zeros(shape)
        self.v = np.zeros(shape)
        self.u_prev = np.zeros(shape)
        self.v_prev = np.zeros(shape)
        # 可視化用のダイ濃度場
        self.dens = np.zeros(shape)
        self.dens_prev = np.zeros(shape)
        # 圧力ソルバ用の一時バッファ（毎ステップ確保し直さない）
        self.p = np.zeros(shape)
        self.div = np.zeros(shape)

        # 障害物（固体）マスク: True = 固体セル
        self.solid = np.zeros(shape, dtype=bool)

        # 線形ソルバ用の red-black 市松マスク（実領域 N×N 上）。
        # red(i+j が偶数) と black を交互に更新する Gauss–Seidel を
        # ベクトル化するために使う。
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        self.red_int = ((ii + jj) % 2 == 0)
        self.black_int = ~self.red_int
        # SOR(逐次過緩和)係数。1<ω<2 で収束を加速する。
        self.omega = 1.7

        # ジェット（送風＋ダイ）ソース。step() の冒頭で、指定領域の速度を
        # 一定値に設定し、ダイを注入する連続ソースとして働く。
        # 「壁を持つ閉じた箱の中で扇風機が流体を吹き出す」イメージ。
        self.jet_mask = np.zeros(shape, dtype=bool)
        self.jet_u = 0.0
        self.jet_v = 0.0
        self.jet_dye = 1.0

        # 壁の扱い。既定は四方を壁で閉じた箱（open_right=False）。
        # Stam の射影法は閉境界（純ノイマン圧力）で最も安定に振る舞う。
        # True にすると右壁をゼロ勾配の流出境界にできる（要 注意: 大域的な
        # 質量保存は保証されないため流速がドリフトしうる）。
        self.open_right = False

    # ------------------------------------------------------------------ #
    # 障害物・流入の設定
    # ------------------------------------------------------------------ #
    def add_circle(self, cx: float, cy: float, radius: float) -> None:
        """中心 (cx, cy)・半径 radius（いずれも格子単位）の円形障害物を追加。"""
        ii, jj = np.meshgrid(
            np.arange(self.N + 2), np.arange(self.N + 2), indexing="ij"
        )
        mask = (ii - cx) ** 2 + (jj - cy) ** 2 <= radius ** 2
        self.solid |= mask

    def add_rectangle(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """矩形障害物 [x0:x1, y0:y1] を追加（格子インデックス）。"""
        self.solid[x0:x1, y0:y1] = True

    def add_jet(
        self,
        cx: float,
        cy: float,
        width: float,
        height: float,
        u_speed: float,
        v_speed: float = 0.0,
        dye: float = 1.0,
    ) -> None:
        """中心 (cx, cy)・幅 width・高さ height（格子単位）の矩形ジェット源を置く。

        毎ステップ、この領域の速度を (u_speed, v_speed) に設定し、ダイを注入する。
        """
        x0 = int(round(cx - width / 2))
        x1 = int(round(cx + width / 2))
        y0 = int(round(cy - height / 2))
        y1 = int(round(cy + height / 2))
        x0 = max(1, x0)
        y0 = max(1, y0)
        x1 = min(self.N + 1, x1)
        y1 = min(self.N + 1, y1)
        self.jet_mask[x0:x1, y0:y1] = True
        self.jet_u = float(u_speed)
        self.jet_v = float(v_speed)
        self.jet_dye = float(dye)

    # ------------------------------------------------------------------ #
    # 境界条件
    # ------------------------------------------------------------------ #
    def set_bnd(self, b: int, x: np.ndarray) -> None:
        """境界条件を適用する。

        b = 1 : x方向速度 u（左右壁で反転＝すべりなし/非貫通）
        b = 2 : y方向速度 v（上下壁で反転）
        b = 0 : スカラ場（圧力・濃度など。壁でコピー＝ノイマン条件）

        加えて、固体セル内では速度を 0 に固定し障害物を表現する。
        """
        N = self.N
        # 左の壁（非貫通: u は反転、その他はコピー）
        x[0, :] = -x[1, :] if b == 1 else x[1, :]
        # 右の壁: open_right なら流出（ゼロ勾配 = コピー）、そうでなければ壁
        if self.open_right:
            x[N + 1, :] = x[N, :]
        else:
            x[N + 1, :] = -x[N, :] if b == 1 else x[N, :]
        # 上下の壁
        x[:, 0] = -x[:, 1] if b == 2 else x[:, 1]
        x[:, N + 1] = -x[:, N] if b == 2 else x[:, N]
        # 角は隣接2セルの平均
        x[0, 0] = 0.5 * (x[1, 0] + x[0, 1])
        x[0, N + 1] = 0.5 * (x[1, N + 1] + x[0, N])
        x[N + 1, 0] = 0.5 * (x[N, 0] + x[N + 1, 1])
        x[N + 1, N + 1] = 0.5 * (x[N, N + 1] + x[N + 1, N])

        # 障害物: 速度は固体内で 0（非貫通・すべりなしの簡易近似）
        if b in (1, 2):
            x[self.solid] = 0.0

    # ------------------------------------------------------------------ #
    # コア演算子（すべて NumPy ベクトル化）
    # ------------------------------------------------------------------ #
    def lin_solve(self, b: int, x: np.ndarray, x0: np.ndarray, a: float, c: float) -> None:
        """連立一次方程式 (I - a∇²)x = x0 を red-black SOR で解く。

        拡散・圧力射影の双方で使う汎用ソルバ。Jacobi 反復は Poisson 方程式
        に対して収束が極端に遅く（〜N² 回必要）、圧力射影が収束せず質量保存
        が破れる。red-black Gauss–Seidel + 逐次過緩和(SOR)は市松状に2分割して
        更新するためベクトル化可能でありながら収束が大幅に速い。
        """
        inv_c = 1.0 / c
        w = self.omega
        xi = x[1:-1, 1:-1]   # 実領域へのビュー（更新するとxにも反映される）
        x0i = x0[1:-1, 1:-1]
        for _ in range(self.iters):
            # red → black の順に更新（black は更新済みの red を参照 = GS性）
            for mask in (self.red_int, self.black_int):
                nb = x[2:, 1:-1] + x[:-2, 1:-1] + x[1:-1, 2:] + x[1:-1, :-2]
                target = (x0i + a * nb) * inv_c
                xi[mask] = (1.0 - w) * xi[mask] + w * target[mask]
                self.set_bnd(b, x)

    def diffuse(self, b: int, x: np.ndarray, x0: np.ndarray, coeff: float) -> None:
        """粘性（または濃度拡散）項 coeff·∇² を陰解法で解く。"""
        a = self.dt * coeff * self.N * self.N
        if a == 0.0:
            x[:] = x0  # 拡散なしならコピーのみ
            self.set_bnd(b, x)
            return
        self.lin_solve(b, x, x0, a, 1 + 4 * a)

    def advect(self, b: int, d: np.ndarray, d0: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
        """移流項を Semi-Lagrangian 法で解く（無条件安定）。

        各格子点について「dt 前にどこにいた粒子か」を逆追跡し、
        その地点の値を双線形補間して持ち込む。
        """
        N = self.N
        dt0 = self.dt * N
        # 実領域の格子座標
        ii, jj = np.meshgrid(np.arange(1, N + 1), np.arange(1, N + 1), indexing="ij")
        # 逆追跡（速度に沿って dt 前の位置へ戻る）
        x = ii - dt0 * u[1:-1, 1:-1]
        y = jj - dt0 * v[1:-1, 1:-1]
        # 領域外に出ないようクランプ
        x = np.clip(x, 0.5, N + 0.5)
        y = np.clip(y, 0.5, N + 0.5)
        i0 = np.floor(x).astype(np.intp)
        j0 = np.floor(y).astype(np.intp)
        i1 = i0 + 1
        j1 = j0 + 1
        # 双線形補間の重み
        s1 = x - i0
        s0 = 1.0 - s1
        t1 = y - j0
        t0 = 1.0 - t1
        d[1:-1, 1:-1] = (
            s0 * (t0 * d0[i0, j0] + t1 * d0[i0, j1])
            + s1 * (t0 * d0[i1, j0] + t1 * d0[i1, j1])
        )
        self.set_bnd(b, d)

    def project(self, u: np.ndarray, v: np.ndarray) -> None:
        """圧力射影により速度場を非圧縮（∇·u = 0）へ補正する。"""
        N = self.N
        h = 1.0 / N
        # 速度の発散を計算
        self.div[1:-1, 1:-1] = -0.5 * h * (
            u[2:, 1:-1] - u[:-2, 1:-1] + v[1:-1, 2:] - v[1:-1, :-2]
        )
        self.p[:] = 0.0
        self.set_bnd(0, self.div)
        self.set_bnd(0, self.p)
        # ポアソン方程式 ∇²p = div を解く
        self.lin_solve(0, self.p, self.div, 1.0, 4.0)
        # 圧力勾配を差し引いて非圧縮化
        u[1:-1, 1:-1] -= 0.5 * (self.p[2:, 1:-1] - self.p[:-2, 1:-1]) / h
        v[1:-1, 1:-1] -= 0.5 * (self.p[1:-1, 2:] - self.p[1:-1, :-2]) / h
        self.set_bnd(1, u)
        self.set_bnd(2, v)

    # ------------------------------------------------------------------ #
    # 1ステップの更新
    # ------------------------------------------------------------------ #
    def apply_jet(self) -> None:
        """ジェット源の速度とダイを設定する（連続ソース）。"""
        if self.jet_mask.any():
            self.u[self.jet_mask] = self.jet_u
            self.v[self.jet_mask] = self.jet_v
            self.dens[self.jet_mask] = self.jet_dye

    def step(self) -> None:
        """Navier–Stokes を1時間ステップ分だけ前進させる。

        障害物・壁は set_bnd 内で境界条件として課される。ジェット源を冒頭で
        付与したのち、Stam の演算子分割を適用する。
        """
        self.apply_jet()

        # --- 速度の更新（粘性 → 射影 → 移流 → 射影） ---
        self.diffuse(1, self.u_prev, self.u, self.visc)
        self.diffuse(2, self.v_prev, self.v, self.visc)
        self.project(self.u_prev, self.v_prev)
        self.advect(1, self.u, self.u_prev, self.u_prev, self.v_prev)
        self.advect(2, self.v, self.v_prev, self.u_prev, self.v_prev)
        self.project(self.u, self.v)

        # --- ダイ（可視化トレーサ）の更新（拡散 → 移流） ---
        self.diffuse(0, self.dens_prev, self.dens, self.diff)
        self.advect(0, self.dens, self.dens_prev, self.u, self.v)
        # Semi-Lagrangian 移流は単調性を保証せず、負の濃度（非物理）の
        # オーバーシュートを生む。濃度を [0, 1] にクランプして除去する。
        np.clip(self.dens, 0.0, 1.0, out=self.dens)
        # 固体内の濃度は描画上 0 にしておく
        self.dens[self.solid] = 0.0

    def speed_field(self) -> np.ndarray:
        """実領域の速度の大きさ |u| を返す（可視化用）。"""
        spd = np.sqrt(self.u ** 2 + self.v ** 2)
        return spd[1:-1, 1:-1]
