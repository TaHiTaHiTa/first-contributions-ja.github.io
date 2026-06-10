"""流体シミュレーションの実行 & 可視化スクリプト。

使い方:
    python run_simulation.py                 # 既定設定で静止画を出力
    python run_simulation.py --animate       # GIF アニメーションも出力
    python run_simulation.py --viscosity 0.01 --steps 400

出力:
    simulation_result.png : 速度の大きさ / 流線 / ダイ濃度 の3面パネル
    simulation.gif        : --animate 指定時のアニメーション
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")  # GUI 非依存のバックエンド（サーバ/CI でも動作）
import matplotlib.pyplot as plt
import numpy as np

from fluid_simulator import FluidSimulator


def build_scene(args: argparse.Namespace) -> FluidSimulator:
    """シミュレータを生成し、障害物と流入を配置する。"""
    sim = FluidSimulator(
        n=args.n,
        viscosity=args.viscosity,
        diffusion=args.diffusion,
        dt=args.dt,
        iterations=args.iterations,
    )
    n = args.n
    # 左壁付近からx正方向へ吹き出すジェット源（扇風機＋ダイ注入）
    sim.add_jet(cx=n * 0.04, cy=n * 0.5, width=n * 0.05, height=n * 0.30,
                u_speed=args.inflow, v_speed=0.0, dye=1.0)
    # 中央やや左寄りに円柱（古典的な「円柱まわりの流れ」）
    sim.add_circle(cx=n * 0.40, cy=n * 0.5, radius=n * 0.08)
    # 流れを乱す矩形障害物を2つ
    sim.add_rectangle(int(n * 0.62), int(n * 0.18), int(n * 0.67), int(n * 0.42))
    sim.add_rectangle(int(n * 0.62), int(n * 0.58), int(n * 0.67), int(n * 0.82))
    return sim


def render_panels(sim: FluidSimulator, title: str, outfile: str) -> None:
    """速度・流線・濃度の3パネル図を保存する。"""
    n = sim.N
    speed = sim.speed_field()
    dens = sim.dens[1:-1, 1:-1]
    solid = sim.solid[1:-1, 1:-1]

    # 描画は (x=横, y=縦) になるよう転置して表示する
    speed_img = np.ma.masked_where(solid, speed).T
    dens_img = np.ma.masked_where(solid, dens).T

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(title, fontsize=13)

    # (1) 速度の大きさ
    im0 = axes[0].imshow(speed_img, origin="lower", cmap="viridis", aspect="equal")
    axes[0].set_title("Speed |u|")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # (2) 流線（速度場のベクトル流線）
    u = sim.u[1:-1, 1:-1].T
    v = sim.v[1:-1, 1:-1].T
    xs = np.arange(n)
    ys = np.arange(n)
    mag = np.sqrt(u ** 2 + v ** 2)
    axes[1].streamplot(xs, ys, u, v, color=mag, cmap="plasma", density=1.4, linewidth=0.8)
    axes[1].imshow(np.ma.masked_where(~solid.T, solid.T), origin="lower",
                   cmap="gray_r", alpha=1.0, aspect="equal")
    axes[1].set_xlim(0, n - 1)
    axes[1].set_ylim(0, n - 1)
    axes[1].set_aspect("equal")
    axes[1].set_title("Streamlines")

    # (3) ダイ濃度（流れの可視化トレーサ）
    im2 = axes[2].imshow(dens_img, origin="lower", cmap="inferno", aspect="equal")
    axes[2].set_title("Dye concentration")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(outfile, dpi=110)
    plt.close(fig)
    print(f"[出力] 静止画を保存しました: {outfile}")


def run_still(args: argparse.Namespace) -> None:
    """指定ステップ数だけ進めて静止画を出力する。"""
    sim = build_scene(args)
    for i in range(args.steps):
        sim.step()
        if (i + 1) % max(1, args.steps // 10) == 0:
            print(f"  step {i + 1}/{args.steps}  max|u|={sim.speed_field().max():.3f}")
    title = (f"2D Navier-Stokes  (viscosity={args.viscosity}, "
             f"steps={args.steps}, N={args.n})")
    render_panels(sim, title, "simulation_result.png")


def run_animation(args: argparse.Namespace) -> None:
    """アニメーション GIF を出力する。"""
    from matplotlib import animation

    sim = build_scene(args)
    n = sim.N
    solid_T = sim.solid[1:-1, 1:-1].T

    fig, ax = plt.subplots(figsize=(6, 6))
    img = ax.imshow(
        np.ma.masked_where(solid_T, sim.dens[1:-1, 1:-1].T),
        origin="lower", cmap="inferno", vmin=0.0, vmax=1.0, aspect="equal",
    )
    ax.set_title(f"Fluid flow (viscosity={args.viscosity})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    steps_per_frame = max(1, args.steps // args.frames)

    def update(frame: int):
        for _ in range(steps_per_frame):
            sim.step()
        data = np.ma.masked_where(solid_T, sim.dens[1:-1, 1:-1].T)
        img.set_data(data)
        return (img,)

    anim = animation.FuncAnimation(fig, update, frames=args.frames, blit=True)
    anim.save("simulation.gif", writer=animation.PillowWriter(fps=15))
    plt.close(fig)
    print("[出力] アニメーションを保存しました: simulation.gif")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2D 非圧縮性流体シミュレーター")
    p.add_argument("--n", type=int, default=128, help="格子解像度（1辺）")
    p.add_argument("--viscosity", type=float, default=5.0e-3, help="動粘性係数 ν")
    p.add_argument("--diffusion", type=float, default=1.0e-4, help="ダイの拡散係数")
    p.add_argument("--dt", type=float, default=0.05, help="時間刻み")
    p.add_argument("--inflow", type=float, default=4.0, help="ジェットの吹き出し速度")
    p.add_argument("--iterations", type=int, default=40, help="線形ソルバ反復回数")
    p.add_argument("--steps", type=int, default=400, help="シミュレーション総ステップ数")
    p.add_argument("--frames", type=int, default=120, help="アニメ用フレーム数")
    p.add_argument("--animate", action="store_true", help="GIF アニメーションを出力")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print("=== 2D 非圧縮性流体シミュレーション ===")
    print(f"  N={args.n}, viscosity={args.viscosity}, dt={args.dt}, "
          f"inflow={args.inflow}, steps={args.steps}")
    run_still(args)
    if args.animate:
        run_animation(args)


if __name__ == "__main__":
    main()
