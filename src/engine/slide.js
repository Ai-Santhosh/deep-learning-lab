// One plain convolution with any stride and padding, for the filter table.
export const size = (n, k, p, s) => Math.floor((n + 2 * p - k) / s) + 1;
export function slide(img, K, n, p, s) { const m = size(n, 3, p, s), o = new Float32Array(m * m); for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) { let t = 0; for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) { const y = i * s + u - p, x = j * s + v - p; if (y >= 0 && y < n && x >= 0 && x < n) t += img[y * n + x] * K[u * 3 + v]; } o[i * m + j] = t; } return { m, o }; }
