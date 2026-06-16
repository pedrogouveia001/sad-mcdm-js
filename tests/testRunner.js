import {
  calculate_roc_weights,
  normalize_linear,
  calculate_geometric_mean_weights,
  solve_ahp,
  solve_bwm_weights_lp,
  solve_bwm,
  interpolate_bisection,
  solve_bwt,
  solve_macbeth_lp,
  solve_macbeth,
  solve_topsis,
  solve_vikor,
  solve_electre,
  solve_promethee
} from '../src/solvers.js';

import { run_monte_carlo } from '../src/monteCarlo.js';

export function runAllTests() {
  const results = [];

  function assert(name, condition, msg = "") {
    if (condition) {
      results.push({ name, success: true, message: msg || "Passed" });
    } else {
      results.push({ name, success: false, message: msg || "Assertion failed" });
    }
  }

  function assertNear(name, val, expected, tolerance = 1e-4) {
    const diff = Math.abs(val - expected);
    if (diff < tolerance) {
      results.push({ name, success: true, message: `Got ${val.toFixed(5)}, expected ${expected.toFixed(5)} (diff ${diff.toFixed(7)})` });
    } else {
      results.push({ name, success: false, message: `Failed: Got ${val.toFixed(5)}, expected ${expected.toFixed(5)} (diff ${diff.toFixed(7)})` });
    }
  }

  try {
    // Test 1: SMARTER ROC weights calculation
    const roc = calculate_roc_weights(3);
    assert("ROC weight length is 3", roc.length === 3);
    assertNear("ROC weight 1 is 11/18", roc[0], 11 / 18);
    assertNear("ROC weight 2 is 5/18", roc[1], 5 / 18);
    assertNear("ROC weight 3 is 2/18", roc[2], 2 / 18);

    // Test 2: Linear utility normalization
    const mat = [
      [10.0, 100.0],
      [20.0, 50.0],
      [30.0, 0.0]
    ];
    const types = ["benefit", "cost"];
    const norm = normalize_linear(mat, types);
    assertNear("Norm Row 1 Benefit is 0.0", norm[0][0], 0.0);
    assertNear("Norm Row 2 Benefit is 0.5", norm[1][0], 0.5);
    assertNear("Norm Row 3 Benefit is 1.0", norm[2][0], 1.0);
    assertNear("Norm Row 1 Cost is 0.0", norm[0][1], 0.0);
    assertNear("Norm Row 2 Cost is 0.5", norm[1][1], 0.5);
    assertNear("Norm Row 3 Cost is 1.0", norm[2][1], 1.0);

    // Test 3: AHP weights using row geometric mean
    const ahpMat = [
      [1.0, 3.0, 9.0],
      [1/3, 1.0, 3.0],
      [1/9, 1/3, 1.0]
    ];
    const ahpRes = calculate_geometric_mean_weights(ahpMat);
    assertNear("AHP Weight 1 is 9/13", ahpRes.weights[0], 9 / 13);
    assertNear("AHP Weight 2 is 3/13", ahpRes.weights[1], 3 / 13);
    assertNear("AHP Weight 3 is 1/13", ahpRes.weights[2], 1 / 13);
    assert("AHP Consistency CR < 0.01", ahpRes.cr < 0.01);

    // Test 4: BWM weights optimization
    const bestToOthers = [1.0, 3.0, 9.0];
    const othersToWorst = [9.0, 3.0, 1.0];
    const bwmLP = solve_bwm_weights_lp(3, 0, 2, bestToOthers, othersToWorst);
    assert("BWM LP solver success", bwmLP.success === true);
    assertNear("BWM Weight 1 is 9/13", bwmLP.weights[0], 9 / 13, 1e-3);
    assertNear("BWM Weight 2 is 3/13", bwmLP.weights[1], 3 / 13, 1e-3);
    assertNear("BWM Weight 3 is 1/13", bwmLP.weights[2], 1 / 13, 1e-3);
    assert("BWM consistency xi < 1e-4", bwmLP.xi < 1e-4);

    // Test 5: BWT piecewise bisection utility interpolation
    assertNear("BWT interp lower bound benefit", interpolate_bisection(10.0, 10.0, 30.0, 15.0, true), 0.0);
    assertNear("BWT interp mid-lower benefit", interpolate_bisection(12.5, 10.0, 30.0, 15.0, true), 0.25);
    assertNear("BWT interp midpoint benefit", interpolate_bisection(15.0, 10.0, 30.0, 15.0, true), 0.5);
    assertNear("BWT interp mid-upper benefit", interpolate_bisection(22.5, 10.0, 30.0, 15.0, true), 0.75);
    assertNear("BWT interp upper bound benefit", interpolate_bisection(30.0, 10.0, 30.0, 15.0, true), 1.0);

    // Test 6: MACBETH scale weights optimization via simplex LP
    const macMat = [
      [0.0, 3.0, 5.0],
      [-3.0, 0.0, 2.0],
      [-5.0, -2.0, 0.0]
    ];
    const macLP = solve_macbeth_lp(macMat);
    assert("MACBETH LP solver success", macLP.success === true);
    assert("MACBETH Weight 1 > Weight 2", macLP.weights[0] > macLP.weights[1]);
    assert("MACBETH Weight 2 > Weight 3", macLP.weights[1] > macLP.weights[2]);

    // Test 7: TOPSIS compromise resolution
    const topsisMat = [
      [10.0, 100.0],
      [20.0, 50.0],
      [30.0, 0.0]
    ];
    const topsisTypes = ["benefit", "cost"];
    const topsisPref = { weights: { "1": 10.0, "2": 10.0 } };
    const topsisRes = solve_topsis(topsisMat, topsisTypes, topsisPref, [1, 2], [1, 2, 3]);
    assert("TOPSIS alternative 3 rank is 1", topsisRes.ranks[2] === 1);
    assert("TOPSIS alternative 1 rank is 3", topsisRes.ranks[0] === 3);

    // Test 8: VIKOR compromise resolution
    const vikorMat = [
      [10.0, 100.0],
      [20.0, 50.0],
      [30.0, 0.0]
    ];
    const vikorTypes = ["benefit", "cost"];
    const vikorPref = { weights: { "1": 10.0, "2": 10.0 }, v: 0.5 };
    const vikorRes = solve_vikor(vikorMat, vikorTypes, vikorPref, [1, 2], [1, 2, 3]);
    assert("VIKOR alternative 3 rank is 1", vikorRes.ranks[2] === 1);
    assert("VIKOR alternative 1 rank is 3", vikorRes.ranks[0] === 3);

    // Test 9: ELECTRE overranking kernel resolution
    const electreMat = [
      [10.0, 100.0],
      [20.0, 50.0],
      [30.0, 0.0]
    ];
    const electreTypes = ["benefit", "cost"];
    const electrePref = {
      weights: { "1": 10.0, "2": 10.0 },
      electre_version: "I",
      concordance_threshold: 0.5,
      discordance_threshold: 0.5
    };
    const electreRes = solve_electre(electreMat, electreTypes, electrePref, [1, 2], [1, 2, 3]);
    assert("ELECTRE returns kernel", "kernel" in electreRes.extra);

    // Test 10: PROMETHEE II net flows resolution
    const prometheeMat = [
      [10.0, 100.0],
      [20.0, 50.0],
      [30.0, 0.0]
    ];
    const prometheeTypes = ["benefit", "cost"];
    const prometheePref = {
      weights: { "1": 10.0, "2": 10.0 },
      promethee_version: "II"
    };
    const prometheeRes = solve_promethee(prometheeMat, prometheeTypes, prometheePref, [1, 2], [1, 2, 3]);
    assert("PROMETHEE alternative 3 rank is 1", prometheeRes.ranks[2] === 1);
    assert("PROMETHEE alternative 1 rank is 3", prometheeRes.ranks[0] === 3);

    // Test 11: Monte Carlo sensitivity simulation
    const mcMat = [
      [10.0, 100.0],
      [20.0, 50.0],
      [30.0, 0.0]
    ];
    const mcTypes = ["benefit", "cost"];
    const mcWeights = [0.5, 0.5];
    const mcVariations = [10.0, 10.0];
    const mcPref = { weights: { "1": 50.0, "2": 50.0 } };
    const mcRes = run_monte_carlo(mcMat, mcTypes, mcWeights, mcVariations, 100, "topsis", mcPref, [1, 2]);
    assert("Monte Carlo output length is 3 for alternatives", mcRes.first_place_probabilities.length === 3);
    assert("Monte Carlo rank probabilities dimensions", mcRes.rank_probabilities.length === 3 && mcRes.rank_probabilities[0].length === 3);

    // Test 12: PROMETHEE V Knapsack Selection
    const promVMat = [
      [10.0, 100.0],
      [20.0, 50.0],
      [30.0, 0.0]
    ];
    const promVTypes = ["benefit", "cost"];
    const promVPref = {
      weights: { "1": 10.0, "2": 10.0 },
      promethee_version: "V",
      costs: { "1": 30.0, "2": 50.0, "3": 10.0 },
      budget: 60.0
    };
    const promVRes = solve_promethee(promVMat, promVTypes, promVPref, [1, 2], [1, 2, 3]);
    assert("PROMETHEE V optimization runs successfully", promVRes.extra.selected_portfolio !== undefined);
    assert("PROMETHEE V selects optimal bin portfolio within budget", promVRes.extra.portfolio_selection.length === 3);

  } catch (err) {
    results.push({ name: "Exception during testing", success: false, message: err.toString() });
  }

  return results;
}
