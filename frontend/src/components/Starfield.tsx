import { useEffect, useRef } from 'react';

interface Star {
  x: number;
  y: number;
  depth: number;
  size: number;
  phase: number;
  speed: number;
  gold: boolean;
}

interface Meteor {
  x: number;
  y: number;
  life: number;
}

interface StarfieldProps {
  /** How crowded the sky is. 1 is the default. */
  density?: number;
  /** Let the sky shift a little with the pointer, and let a meteor pass now and then. */
  lively?: boolean;
}

/**
 * A quiet night sky behind the dark bands of the app. Pure decoration.
 * It stops when it is off screen, when the tab is hidden, and for readers
 * who ask for reduced motion (they get a still sky).
 */
export function Starfield({ density = 1, lively = false }: StarfieldProps) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const context = canvas?.getContext('2d');
    if (!canvas || !context) return undefined;

    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    let width = 0;
    let height = 0;
    let stars: Star[] = [];
    let meteor: Meteor | null = null;
    let nextMeteor = 2500;
    let frame = 0;
    let onScreen = true;
    let aimX = 0;
    let aimY = 0;
    let shiftX = 0;
    let shiftY = 0;

    const draw = (time: number) => {
      context.clearRect(0, 0, width, height);
      shiftX += (aimX - shiftX) * 0.04;
      shiftY += (aimY - shiftY) * 0.04;
      for (const star of stars) {
        const twinkle = still ? 0.85 : 0.6 + 0.4 * Math.sin(star.phase + time * 0.001 * star.speed);
        const drift = still ? 0 : time * 0.003 * star.depth;
        const x = (((star.x + drift + shiftX * star.depth * 26) % width) + width) % width;
        const y = star.y + shiftY * star.depth * 18;
        context.globalAlpha = twinkle * (0.35 + 0.65 * star.depth);
        context.fillStyle = star.gold ? '#f2c574' : '#dfe8ff';
        context.beginPath();
        context.arc(x, y, star.size, 0, Math.PI * 2);
        context.fill();
      }
      if (meteor) {
        const tail = 120;
        const gradient = context.createLinearGradient(meteor.x, meteor.y, meteor.x - tail, meteor.y - tail * 0.45);
        gradient.addColorStop(0, 'rgba(255, 255, 255, 0.9)');
        gradient.addColorStop(1, 'rgba(255, 255, 255, 0)');
        context.globalAlpha = Math.min(1, meteor.life);
        context.strokeStyle = gradient;
        context.lineWidth = 1.4;
        context.beginPath();
        context.moveTo(meteor.x, meteor.y);
        context.lineTo(meteor.x - tail, meteor.y - tail * 0.45);
        context.stroke();
      }
      context.globalAlpha = 1;
    };

    const resize = () => {
      const box = canvas.getBoundingClientRect();
      width = Math.max(1, box.width);
      height = Math.max(1, box.height);
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      const count = Math.round(Math.min(260, ((width * height) / 5200) * density));
      stars = Array.from({ length: count }, () => {
        const depth = 0.2 + Math.random() * 0.8;
        return {
          x: Math.random() * width,
          y: Math.random() * height,
          depth,
          size: 0.35 + depth * Math.random() * 1.25,
          phase: Math.random() * Math.PI * 2,
          speed: 0.4 + Math.random() * 1.4,
          gold: Math.random() < 0.07,
        };
      });
      draw(performance.now());
    };

    let last = performance.now();
    const loop = (time: number) => {
      const elapsed = Math.min(64, time - last);
      last = time;
      if (lively) {
        if (meteor) {
          meteor.x += elapsed * 0.55;
          meteor.y += elapsed * 0.25;
          meteor.life -= elapsed / 900;
          if (meteor.life <= 0) meteor = null;
        } else {
          nextMeteor -= elapsed;
          if (nextMeteor <= 0) {
            meteor = { x: Math.random() * width * 0.6, y: Math.random() * height * 0.35, life: 1 };
            nextMeteor = 5000 + Math.random() * 7000;
          }
        }
      }
      draw(time);
      frame = onScreen && !document.hidden ? requestAnimationFrame(loop) : 0;
    };

    const start = () => {
      if (still || frame) return;
      last = performance.now();
      frame = requestAnimationFrame(loop);
    };

    resize();
    start();

    const sizeWatcher = new ResizeObserver(resize);
    sizeWatcher.observe(canvas);
    const viewWatcher = new IntersectionObserver(([entry]) => {
      onScreen = entry.isIntersecting;
      if (onScreen) start();
    });
    viewWatcher.observe(canvas);
    const onVisibility = () => {
      if (!document.hidden && onScreen) start();
    };
    const onPointer = (event: PointerEvent) => {
      aimX = event.clientX / window.innerWidth - 0.5;
      aimY = event.clientY / window.innerHeight - 0.5;
    };
    document.addEventListener('visibilitychange', onVisibility);
    if (lively && !still) window.addEventListener('pointermove', onPointer, { passive: true });

    return () => {
      cancelAnimationFrame(frame);
      sizeWatcher.disconnect();
      viewWatcher.disconnect();
      document.removeEventListener('visibilitychange', onVisibility);
      window.removeEventListener('pointermove', onPointer);
    };
  }, [density, lively]);

  return <canvas ref={ref} className="starfield" aria-hidden="true" />;
}
