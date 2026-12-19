import { describe, expect, it } from "vitest";
import vectors from "../src/data/generated/exact-vectors.json";
import {
  constants,
  dustAgeEllipse,
  exactPosterior,
  mutualInformation,
  observation,
} from "../src/lib/exact";

const close = (a: number, b: number, tol = 1e-9) => {
  expect(Math.abs(a - b), `${a} vs ${b}`).toBeLessThanOrEqual(tol);
};

describe("library-exported constants", () => {
  it("match the exported band and parameter names", () => {
    expect(constants.param_names).toEqual(["log_mass", "dust_Av", "age"]);
    expect(constants.band_names).toEqual(["u", "g", "r", "i", "z"]);
  });
});

describe("exact posterior against Python library test vectors", () => {
  for (const v of vectors.vectors) {
    it(`k=${v.k}, noise_scale=${v.noise_scale}`, () => {
      const x = observation(v.k, v.noise_scale);
      v.x_obs.forEach((expected, i) => close(x[i], expected));
      const { m_post, S_post } = exactPosterior(v.k, v.noise_scale, x);
      v.m_post.forEach((expected, i) => close(m_post[i], expected));
      v.S_post.forEach((row, i) => row.forEach((expected, j) => close(S_post[i][j], expected)));
      close(mutualInformation(v.k, v.noise_scale), v.mi_nats);
      const ellipse = dustAgeEllipse(S_post);
      expect(Number.isFinite(ellipse.rx) && ellipse.rx > 0).toBe(true);
      expect(Number.isFinite(ellipse.ry) && ellipse.ry > 0).toBe(true);
    });
  }
});
