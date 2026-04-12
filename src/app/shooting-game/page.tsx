"use client";

import { useRef, useEffect, useState, useCallback } from "react";

const CANVAS_WIDTH = 480;
const CANVAS_HEIGHT = 640;

const PLAYER_WIDTH = 40;
const PLAYER_HEIGHT = 32;
const PLAYER_SPEED = 5;

const BULLET_WIDTH = 4;
const BULLET_HEIGHT = 12;
const BULLET_SPEED = 8;
const BULLET_COOLDOWN = 150;

const ENEMY_WIDTH = 36;
const ENEMY_HEIGHT = 28;
const ENEMY_BASE_SPEED = 1.5;

const STAR_COUNT = 80;

const PARTICLE_COUNT = 8;
const PARTICLE_LIFE = 30;

interface Bullet {
  x: number;
  y: number;
}

interface Enemy {
  x: number;
  y: number;
  speed: number;
  type: number;
}

interface Star {
  x: number;
  y: number;
  speed: number;
  brightness: number;
}

interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  color: string;
}

type GameState = "title" | "playing" | "gameover";

function createStars(): Star[] {
  return Array.from({ length: STAR_COUNT }, () => ({
    x: Math.random() * CANVAS_WIDTH,
    y: Math.random() * CANVAS_HEIGHT,
    speed: 0.5 + Math.random() * 2,
    brightness: 0.3 + Math.random() * 0.7,
  }));
}

function drawPlayer(ctx: CanvasRenderingContext2D, x: number, y: number) {
  ctx.fillStyle = "#4fc3f7";
  ctx.beginPath();
  ctx.moveTo(x, y - PLAYER_HEIGHT / 2);
  ctx.lineTo(x - PLAYER_WIDTH / 2, y + PLAYER_HEIGHT / 2);
  ctx.lineTo(x + PLAYER_WIDTH / 2, y + PLAYER_HEIGHT / 2);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "#81d4fa";
  ctx.beginPath();
  ctx.moveTo(x, y - PLAYER_HEIGHT / 2 + 6);
  ctx.lineTo(x - PLAYER_WIDTH / 4, y + PLAYER_HEIGHT / 2);
  ctx.lineTo(x + PLAYER_WIDTH / 4, y + PLAYER_HEIGHT / 2);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "#e0f7fa";
  ctx.beginPath();
  ctx.arc(x, y + 4, 4, 0, Math.PI * 2);
  ctx.fill();
}

function drawEnemy(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  type: number,
) {
  const colors = ["#ef5350", "#ff7043", "#ab47bc", "#66bb6a"];
  const color = colors[type % colors.length];

  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x, y + ENEMY_HEIGHT / 2);
  ctx.lineTo(x - ENEMY_WIDTH / 2, y - ENEMY_HEIGHT / 2);
  ctx.lineTo(x - ENEMY_WIDTH / 4, y - ENEMY_HEIGHT / 4);
  ctx.lineTo(x, y - ENEMY_HEIGHT / 2);
  ctx.lineTo(x + ENEMY_WIDTH / 4, y - ENEMY_HEIGHT / 4);
  ctx.lineTo(x + ENEMY_WIDTH / 2, y - ENEMY_HEIGHT / 2);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "#fff";
  ctx.beginPath();
  ctx.arc(x - 6, y, 3, 0, Math.PI * 2);
  ctx.arc(x + 6, y, 3, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#000";
  ctx.beginPath();
  ctx.arc(x - 5, y + 1, 1.5, 0, Math.PI * 2);
  ctx.arc(x + 7, y + 1, 1.5, 0, Math.PI * 2);
  ctx.fill();
}

function drawBullet(ctx: CanvasRenderingContext2D, x: number, y: number) {
  const gradient = ctx.createLinearGradient(x, y - BULLET_HEIGHT, x, y);
  gradient.addColorStop(0, "#fff");
  gradient.addColorStop(1, "#4fc3f7");
  ctx.fillStyle = gradient;
  ctx.fillRect(
    x - BULLET_WIDTH / 2,
    y - BULLET_HEIGHT,
    BULLET_WIDTH,
    BULLET_HEIGHT,
  );
}

export default function ShootingGame() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [gameState, setGameState] = useState<GameState>("title");
  const [score, setScore] = useState(0);
  const [highScore, setHighScore] = useState(0);

  const gameRef = useRef({
    playerX: CANVAS_WIDTH / 2,
    bullets: [] as Bullet[],
    enemies: [] as Enemy[],
    stars: createStars(),
    particles: [] as Particle[],
    keys: {} as Record<string, boolean>,
    lastShot: 0,
    score: 0,
    spawnTimer: 0,
    spawnInterval: 60,
    frameCount: 0,
    animationId: 0,
    touchX: null as number | null,
    isTouching: false,
  });

  const startGame = useCallback(() => {
    const g = gameRef.current;
    g.playerX = CANVAS_WIDTH / 2;
    g.bullets = [];
    g.enemies = [];
    g.particles = [];
    g.score = 0;
    g.spawnTimer = 0;
    g.spawnInterval = 60;
    g.frameCount = 0;
    g.lastShot = 0;
    setScore(0);
    setGameState("playing");
  }, []);

  const handleGameOver = useCallback(() => {
    const g = gameRef.current;
    setScore(g.score);
    setHighScore((prev) => Math.max(prev, g.score));
    setGameState("gameover");
    cancelAnimationFrame(g.animationId);
  }, []);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      gameRef.current.keys[e.key] = true;
      if (e.key === " " || e.key === "ArrowUp" || e.key === "ArrowDown") {
        e.preventDefault();
      }
    };
    const handleKeyUp = (e: KeyboardEvent) => {
      gameRef.current.keys[e.key] = false;
    };
    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("keyup", handleKeyUp);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("keyup", handleKeyUp);
    };
  }, []);

  useEffect(() => {
    if (gameState !== "playing") return;

    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const g = gameRef.current;

    function spawnEnemy() {
      const type = Math.floor(Math.random() * 4);
      g.enemies.push({
        x: ENEMY_WIDTH / 2 + Math.random() * (CANVAS_WIDTH - ENEMY_WIDTH),
        y: -ENEMY_HEIGHT,
        speed: ENEMY_BASE_SPEED + Math.random() * (g.frameCount / 1000),
        type,
      });
    }

    function spawnParticles(x: number, y: number, color: string) {
      for (let i = 0; i < PARTICLE_COUNT; i++) {
        const angle = (Math.PI * 2 * i) / PARTICLE_COUNT + Math.random() * 0.5;
        const speed = 1 + Math.random() * 3;
        g.particles.push({
          x,
          y,
          vx: Math.cos(angle) * speed,
          vy: Math.sin(angle) * speed,
          life: PARTICLE_LIFE,
          color,
        });
      }
    }

    function update() {
      g.frameCount++;

      if (g.keys["ArrowLeft"] || g.keys["a"]) {
        g.playerX = Math.max(PLAYER_WIDTH / 2, g.playerX - PLAYER_SPEED);
      }
      if (g.keys["ArrowRight"] || g.keys["d"]) {
        g.playerX = Math.min(
          CANVAS_WIDTH - PLAYER_WIDTH / 2,
          g.playerX + PLAYER_SPEED,
        );
      }

      if (g.isTouching && g.touchX !== null) {
        const diff = g.touchX - g.playerX;
        if (Math.abs(diff) > 2) {
          g.playerX += Math.sign(diff) * Math.min(PLAYER_SPEED, Math.abs(diff));
        }
        g.playerX = Math.max(
          PLAYER_WIDTH / 2,
          Math.min(CANVAS_WIDTH - PLAYER_WIDTH / 2, g.playerX),
        );
      }

      const now = performance.now();
      if (
        (g.keys[" "] || g.keys["ArrowUp"] || g.isTouching) &&
        now - g.lastShot > BULLET_COOLDOWN
      ) {
        g.bullets.push({ x: g.playerX, y: CANVAS_HEIGHT - 60 });
        g.lastShot = now;
      }

      g.bullets = g.bullets.filter((b) => {
        b.y -= BULLET_SPEED;
        return b.y > -BULLET_HEIGHT;
      });

      g.spawnTimer++;
      if (g.spawnTimer >= g.spawnInterval) {
        spawnEnemy();
        g.spawnTimer = 0;
        g.spawnInterval = Math.max(15, 60 - g.frameCount / 200);
      }

      g.enemies = g.enemies.filter((e) => {
        e.y += e.speed;
        if (e.y > CANVAS_HEIGHT + ENEMY_HEIGHT) {
          return false;
        }
        return true;
      });

      for (let i = g.enemies.length - 1; i >= 0; i--) {
        const e = g.enemies[i];
        for (let j = g.bullets.length - 1; j >= 0; j--) {
          const b = g.bullets[j];
          if (
            Math.abs(b.x - e.x) < (ENEMY_WIDTH + BULLET_WIDTH) / 2 &&
            Math.abs(b.y - e.y) < (ENEMY_HEIGHT + BULLET_HEIGHT) / 2
          ) {
            const colors = ["#ef5350", "#ff7043", "#ab47bc", "#66bb6a"];
            spawnParticles(e.x, e.y, colors[e.type % colors.length]);
            g.enemies.splice(i, 1);
            g.bullets.splice(j, 1);
            g.score += 100;
            setScore(g.score);
            break;
          }
        }
      }

      const playerY = CANVAS_HEIGHT - 40;
      for (const e of g.enemies) {
        if (
          Math.abs(e.x - g.playerX) < (ENEMY_WIDTH + PLAYER_WIDTH) / 2 - 4 &&
          Math.abs(e.y - playerY) < (ENEMY_HEIGHT + PLAYER_HEIGHT) / 2 - 4
        ) {
          spawnParticles(g.playerX, playerY, "#4fc3f7");
          handleGameOver();
          return;
        }
      }

      g.stars.forEach((s) => {
        s.y += s.speed;
        if (s.y > CANVAS_HEIGHT) {
          s.y = 0;
          s.x = Math.random() * CANVAS_WIDTH;
        }
      });

      g.particles = g.particles.filter((p) => {
        p.x += p.vx;
        p.y += p.vy;
        p.life--;
        return p.life > 0;
      });
    }

    function draw() {
      if (!ctx) return;
      ctx.fillStyle = "#0a0e27";
      ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);

      g.stars.forEach((s) => {
        ctx.fillStyle = `rgba(255, 255, 255, ${s.brightness})`;
        ctx.fillRect(s.x, s.y, s.speed > 1.5 ? 2 : 1, s.speed > 1.5 ? 2 : 1);
      });

      g.bullets.forEach((b) => drawBullet(ctx, b.x, b.y));
      g.enemies.forEach((e) => drawEnemy(ctx, e.x, e.y, e.type));

      g.particles.forEach((p) => {
        const alpha = p.life / PARTICLE_LIFE;
        ctx.globalAlpha = alpha;
        ctx.fillStyle = p.color;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3 * alpha, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.globalAlpha = 1;

      drawPlayer(ctx, g.playerX, CANVAS_HEIGHT - 40);

      ctx.fillStyle = "#fff";
      ctx.font = "bold 16px monospace";
      ctx.textAlign = "left";
      ctx.fillText(`SCORE: ${g.score}`, 12, 28);
    }

    function gameLoop() {
      update();
      draw();
      g.animationId = requestAnimationFrame(gameLoop);
    }

    g.animationId = requestAnimationFrame(gameLoop);

    return () => {
      cancelAnimationFrame(g.animationId);
    };
  }, [gameState, handleGameOver]);

  const handleCanvasTouch = useCallback(
    (e: React.TouchEvent<HTMLCanvasElement>) => {
      e.preventDefault();
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const scaleX = CANVAS_WIDTH / rect.width;
      gameRef.current.touchX = (e.touches[0].clientX - rect.left) * scaleX;
      gameRef.current.isTouching = true;
    },
    [],
  );

  const handleTouchEnd = useCallback(() => {
    gameRef.current.isTouching = false;
    gameRef.current.touchX = null;
  }, []);

  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-[#0a0e27]">
      <div className="relative">
        <canvas
          ref={canvasRef}
          width={CANVAS_WIDTH}
          height={CANVAS_HEIGHT}
          className="block max-h-[80vh] w-full max-w-[480px] rounded-lg border-2 border-[#1a1f4a]"
          style={{ imageRendering: "pixelated" }}
          onTouchStart={handleCanvasTouch}
          onTouchMove={handleCanvasTouch}
          onTouchEnd={handleTouchEnd}
        />

        {gameState === "title" && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/60">
            <h1 className="mb-2 text-4xl font-bold tracking-wider text-cyan-400">
              SPACE SHOOTER
            </h1>
            <p className="mb-8 text-sm text-gray-400">宇宙を守れ！</p>
            <button
              onClick={startGame}
              className="rounded-lg bg-cyan-500 px-8 py-3 text-lg font-bold text-white transition-colors hover:bg-cyan-400"
            >
              START
            </button>
            <div className="mt-8 text-center text-xs text-gray-500">
              <p>← → / A D : 移動</p>
              <p>SPACE / ↑ : 発射</p>
              <p className="mt-1">タッチ操作対応</p>
            </div>
          </div>
        )}

        {gameState === "gameover" && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/70">
            <h2 className="mb-4 text-3xl font-bold text-red-400">GAME OVER</h2>
            <p className="mb-2 text-xl text-white">SCORE: {score}</p>
            <p className="mb-8 text-sm text-yellow-400">
              HIGH SCORE: {highScore}
            </p>
            <button
              onClick={startGame}
              className="rounded-lg bg-cyan-500 px-8 py-3 text-lg font-bold text-white transition-colors hover:bg-cyan-400"
            >
              RETRY
            </button>
          </div>
        )}
      </div>

      {gameState === "playing" && (
        <div className="mt-4 text-center text-sm text-gray-500">
          <span>← → : 移動 | SPACE : 発射</span>
        </div>
      )}
    </div>
  );
}
