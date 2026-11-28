const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const ease = (x) => { x = clamp(x); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
const prog = (t, a, b) => ease((t - a) / (b - a));
const $ = (id) => document.getElementById(id);
function show(id, t, a, d = 0.5, dy = 14, out = null, dout = 0.4) {
  const el = typeof id === 'string' ? $(id) : id;
  let o = prog(t, a, a + d);
  if (out !== null) o *= 1 - prog(t, out, out + dout);
  el.style.opacity = o;
  el.style.transform = `translateY(${(1 - prog(t, a, a + d)) * dy}px)`;
  el.style.display = o <= 0.001 ? 'none' : '';
}
const lerp = (a, b, x) => a + (b - a) * x;
