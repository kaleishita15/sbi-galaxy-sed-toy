/* Exact linear-Gaussian posterior and mutual information.
 * Constants come from the Python library export, never from literals here. */
import rawConstants from "../data/generated/model-constants.json";

export interface ModelConstants {
  param_names: string[];
  band_names: string[];
  A: number[][];
  b: number[];
  mu_prior: number[];
  sigma_prior: number[];
  noise_std: number[];
  observation_rule: string;
  source: string;
}

export const constants = rawConstants as ModelConstants;

export type Vec = number[];
export type Mat = number[][];

const diag = (v: Vec): Mat => v.map((x, i) => v.map((_, j) => (i === j ? x : 0)));

export function transpose(A: Mat): Mat {
  return A[0].map((_, j) => A.map((row) => row[j]));
}

export function matMul(A: Mat, B: Mat): Mat {
  return A.map((row) => B[0].map((_, j) => row.reduce((s, v, k) => s + v * B[k][j], 0)));
}

export function matVec(A: Mat, v: Vec): Vec {
  return A.map((row) => row.reduce((s, x, j) => s + x * v[j], 0));
}

export function inverse(A: Mat): Mat {
  const n = A.length;
  const M = A.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-14) throw new Error("singular matrix");
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const d = M[col][col];
    for (let j = 0; j < 2 * n; j++) M[col][j] /= d;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let j = 0; j < 2 * n; j++) M[r][j] -= f * M[col][j];
    }
  }
  return M.map((row) => row.slice(n));
}

export function logdetSPD(A: Mat): number {
  const n = A.length;
  const L = Array.from({ length: n }, () => Array(n).fill(0));
  let logdet = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) {
        if (s <= 0) throw new Error("not positive definite");
        L[i][j] = Math.sqrt(s);
        logdet += 2 * Math.log(L[i][j]);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  }
  return logdet;
}

export function bandMatrices(k: number, noiseScale: number) {
  if (!Number.isInteger(k) || k < 1 || k > constants.band_names.length) {
    throw new RangeError(`band count must be 1..${constants.band_names.length}`);
  }
  const A = constants.A.slice(0, k);
  const b = constants.b.slice(0, k);
  const std = constants.noise_std.slice(0, k).map((s) => s * noiseScale);
  const S0 = diag(constants.sigma_prior);
  const Sn = diag(std.map((s) => s * s));
  return { A, b, std, S0, Sn };
}

/** One-sigma-offset observation derived from the library constants. */
export function observation(k: number, noiseScale: number): Vec {
  const { A, b, std } = bandMatrices(k, noiseScale);
  return A.map((row, i) => row.reduce((s, v, j) => s + v * constants.mu_prior[j], 0) + b[i] + std[i]);
}

export function exactPosterior(k: number, noiseScale: number, x: Vec) {
  const { A, b, std } = bandMatrices(k, noiseScale);
  const S0inv = diag(constants.sigma_prior.map((s) => 1 / s));
  const Sninv = diag(std.map((s) => 1 / (s * s)));
  const S_post = inverse(
    matMul(matMul(transpose(A), Sninv), A).map((row, i) => row.map((v, j) => v + S0inv[i][j])),
  );
  const rhs = matVec(S0inv, constants.mu_prior).map(
    (v, i) => v + matVec(matMul(transpose(A), Sninv), x.map((xv, j) => xv - b[j]))[i],
  );
  const m_post = matVec(S_post, rhs);
  return { m_post, S_post };
}

/** Closed-form mutual information in nats for the first k bands. */
export function mutualInformation(k: number, noiseScale = 1): number {
  const { A, S0, Sn } = bandMatrices(k, noiseScale);
  const Sx = matMul(matMul(A, S0), transpose(A)).map((row, i) => row.map((v, j) => v + Sn[i][j]));
  return 0.5 * (logdetSPD(Sx) - logdetSPD(Sn));
}

/** Two-sigma ellipse in the (dust, age) plane: indices 1 and 2. */
export function dustAgeEllipse(S_post: Mat) {
  const a = S_post[1][1];
  const bb = S_post[1][2];
  const d = S_post[2][2];
  const mid = (a + d) / 2;
  const half = Math.sqrt(((a - d) / 2) ** 2 + bb * bb);
  const l1 = mid + half;
  const l2 = mid - half;
  return {
    angleDeg: (Math.atan2(l1 - a, bb) * 180) / Math.PI,
    rx: 2 * Math.sqrt(Math.max(l1, 0)),
    ry: 2 * Math.sqrt(Math.max(l2, 0)),
  };
}
