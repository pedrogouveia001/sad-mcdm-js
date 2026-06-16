import { solveLP, solveBinaryLP, Constraint } from './simplex.js';

// --- Helper Functions ---

function getRanks(scores: number[], descending: boolean = true): number[] {
  const n = scores.length;
  const indices = Array.from({ length: n }, (_, i) => i);
  indices.sort((a, b) => {
    const scoreA = scores[a];
    const scoreB = scores[b];
    if (Math.abs(scoreA - scoreB) > 1e-9) {
      return descending ? scoreB - scoreA : scoreA - scoreB;
    }
    return a - b; // stable tie resolution (ties.method = "first")
  });
  const ranks = new Array(n);
  for (let rank = 0; rank < n; rank++) {
    ranks[indices[rank]] = rank + 1;
  }
  return ranks;
}

export function calculate_geometric_mean_weights(mat: number[][]): { weights: number[]; cr: number } {
  const n = mat.length;
  if (n <= 2) {
    return { weights: new Array(n).fill(1 / n), cr: 0.0 };
  }

  // Row geometric means
  const geomMeans = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    let sumLog = 0;
    for (let j = 0; j < n; j++) {
      sumLog += Math.log(mat[i][j]);
    }
    geomMeans[i] = Math.exp(sumLog / n);
  }

  // Normalize
  const sumGeom = geomMeans.reduce((a, b) => a + b, 0);
  const weights = geomMeans.map(x => x / sumGeom);

  // Principal eigenvalue lambda_max
  const weightedSum = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      weightedSum[i] += mat[i][j] * weights[j];
    }
  }

  let lambdaMax = 0;
  for (let i = 0; i < n; i++) {
    lambdaMax += weightedSum[i] / weights[i];
  }
  lambdaMax /= n;

  // Consistency Index (CI)
  const ci = (lambdaMax - n) / (n - 1);

  // Consistency Ratio (CR)
  const randomIndex = [0.0, 0.0, 0.58, 0.90, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49];
  const ri = n <= randomIndex.length ? randomIndex[n - 1] : 1.49;
  const cr = ri > 0 ? ci / ri : 0.0;

  return { weights, cr };
}

function map_ratio_to_score(ratio: number): number {
  if (ratio <= 1.05) return 1;
  if (ratio <= 1.2) return 2;
  if (ratio >= 3.0) return 9;
  const score = 2 + (ratio - 1.2) * (7.0 / 1.8);
  return Math.round(score);
}

function map_ratio_to_saaty(val_i: number, val_j: number, is_benefit: boolean = true): number {
  if (val_i === val_j) return 1.0;
  let vI = val_i;
  let vJ = val_j;
  if (!is_benefit) {
    vI = val_j;
    vJ = val_i;
  }

  let ratio: number;
  if (vJ === 0) {
    ratio = vI > 0 ? 9.0 : 1.0;
  } else {
    ratio = vI / vJ;
  }

  if (ratio < 1.0) {
    const invRatio = 1.0 / ratio;
    const score = map_ratio_to_score(invRatio);
    return 1.0 / score;
  } else {
    const score = map_ratio_to_score(ratio);
    return score;
  }
}

// --- 1. solve_ahp ---

export function solve_ahp(
  matrix_data: number[][],
  criteria_types: string[],
  preference_data: any,
  criteria_ids: number[],
  alternatives_ids: number[]
) {
  const m = alternatives_ids.length;
  const n = criteria_ids.length;

  // Elicit Criteria Weights
  let critMatrix: number[][];
  if (preference_data && preference_data.criteria_matrix) {
    critMatrix = preference_data.criteria_matrix.map((row: any) => [...row]);
  } else {
    critMatrix = Array.from({ length: n }, () => new Array(n).fill(1.0));
  }

  // Enforce reciprocal
  for (let i = 0; i < n; i++) {
    critMatrix[i][i] = 1.0;
    for (let j = i + 1; j < n; j++) {
      if (critMatrix[i][j] === 0) critMatrix[i][j] = 1.0;
      critMatrix[j][i] = 1.0 / critMatrix[i][j];
    }
  }

  const critRes = calculate_geometric_mean_weights(critMatrix);
  const critWeights = critRes.weights;
  const critCR = critRes.cr;

  // Elicit Alternative Priorities
  const normMatrix = Array.from({ length: m }, () => new Array(n).fill(0.0));
  const altCRs: Record<string, number> = {};

  const altMatricesPref = (preference_data && preference_data.alternatives_matrices) || {};

  for (let j = 0; j < n; j++) {
    const cidStr = String(criteria_ids[j]);
    let altMatrix: number[][];

    if (cidStr in altMatricesPref) {
      altMatrix = altMatricesPref[cidStr].map((row: any) => [...row]);
    } else {
      altMatrix = Array.from({ length: m }, () => new Array(m).fill(1.0));
      const isBenefit = criteria_types[j] === 'benefit';
      for (let r = 0; r < m; r++) {
        const valR = matrix_data[r][j];
        for (let c = 0; c < m; c++) {
          const valC = matrix_data[c][j];
          altMatrix[r][c] = map_ratio_to_saaty(valR, valC, isBenefit);
        }
      }
    }

    // Enforce reciprocal
    for (let r = 0; r < m; r++) {
      altMatrix[r][r] = 1.0;
      for (let c = r + 1; c < m; c++) {
        if (altMatrix[r][c] === 0) altMatrix[r][c] = 1.0;
        altMatrix[c][r] = 1.0 / altMatrix[r][c];
      }
    }

    const altRes = calculate_geometric_mean_weights(altMatrix);
    for (let r = 0; r < m; r++) {
      normMatrix[r][j] = altRes.weights[r];
    }
    altCRs[cidStr] = altRes.cr;
  }

  // Compute global scores
  const globalScores = new Array(m).fill(0);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      globalScores[i] += normMatrix[i][j] * critWeights[j];
    }
  }

  const ranks = getRanks(globalScores, true);

  return {
    weights: critWeights,
    normalized_matrix: normMatrix,
    global_scores: globalScores,
    ranks,
    criteria_cr: critCR,
    alternatives_cr: altCRs
  };
}

// --- 2. solve_bwm ---

export function solve_bwm_weights_lp(
  n: number,
  bestIdx: number,
  worstIdx: number,
  bestToOthers: number[],
  othersToWorst: number[]
) {
  const objective = new Array(n + 1).fill(0);
  objective[n] = 1.0; // minimize xi

  const constraints: Constraint[] = [];

  // Sum w_j = 1
  const sumLhs = new Array(n + 1).fill(0);
  for (let j = 0; j < n; j++) sumLhs[j] = 1.0;
  constraints.push({ lhs: sumLhs, type: '=', rhs: 1.0 });

  // w_j <= 1 bounds
  for (let j = 0; j < n; j++) {
    const boundLhs = new Array(n + 1).fill(0);
    boundLhs[j] = 1.0;
    constraints.push({ lhs: boundLhs, type: '<=', rhs: 1.0 });
  }

  // Inequalities
  for (let j = 0; j < n; j++) {
    const aBj = bestToOthers[j];
    const ajW = othersToWorst[j];

    if (j !== bestIdx) {
      // w_B - a_Bj * w_j - xi <= 0
      const lhs1 = new Array(n + 1).fill(0);
      lhs1[bestIdx] = 1.0;
      lhs1[j] = -aBj;
      lhs1[n] = -1.0;
      constraints.push({ lhs: lhs1, type: '<=', rhs: 0.0 });

      // -w_B + a_Bj * w_j - xi <= 0
      const lhs2 = new Array(n + 1).fill(0);
      lhs2[bestIdx] = -1.0;
      lhs2[j] = aBj;
      lhs2[n] = -1.0;
      constraints.push({ lhs: lhs2, type: '<=', rhs: 0.0 });
    }

    if (j !== worstIdx) {
      // w_j - a_jW * w_W - xi <= 0
      const lhs3 = new Array(n + 1).fill(0);
      lhs3[j] = 1.0;
      lhs3[worstIdx] = -ajW;
      lhs3[n] = -1.0;
      constraints.push({ lhs: lhs3, type: '<=', rhs: 0.0 });

      // -w_j + a_jW * w_W - xi <= 0
      const lhs4 = new Array(n + 1).fill(0);
      lhs4[j] = -1.0;
      lhs4[worstIdx] = ajW;
      lhs4[n] = -1.0;
      constraints.push({ lhs: lhs4, type: '<=', rhs: 0.0 });
    }
  }

  const res = solveLP(objective, true, constraints);
  if (res.success) {
    let weights = res.solution.slice(0, n);
    const xi = res.solution[n];
    weights = weights.map(w => Math.max(0, Math.min(1, w)));
    const sum = weights.reduce((a, b) => a + b, 0);
    if (sum > 0) weights = weights.map(w => w / sum);
    return { weights, xi, success: true };
  } else {
    return { weights: new Array(n).fill(1 / n), xi: 0.0, success: false };
  }
}

export function solve_bwm(
  matrix_data: number[][],
  criteria_types: string[],
  preference_data: any,
  criteria_ids: number[],
  alternatives_ids: number[]
) {
  const m = alternatives_ids.length;
  const n = criteria_ids.length;

  let bestIdx = parseInt(preference_data.best_idx);
  if (!isNaN(bestIdx) && bestIdx < n) bestIdx = bestIdx; // Python/Database is 0-based
  else bestIdx = 0;

  let worstIdx = parseInt(preference_data.worst_idx);
  if (!isNaN(worstIdx) && worstIdx < n) worstIdx = worstIdx;
  else worstIdx = n - 1;

  let bestToOthers = preference_data.best_to_others || [];
  if (bestToOthers.length !== n) bestToOthers = new Array(n).fill(1.0);
  else bestToOthers = bestToOthers.map(Number);

  let othersToWorst = preference_data.others_to_worst || [];
  if (othersToWorst.length !== n) othersToWorst = new Array(n).fill(1.0);
  else othersToWorst = othersToWorst.map(Number);

  const critRes = solve_bwm_weights_lp(n, bestIdx, worstIdx, bestToOthers, othersToWorst);
  const critWeights = critRes.weights;
  const xi = critRes.xi;
  const critSuccess = critRes.success;

  // Elicit Alternative Priorities (same as AHP)
  const normMatrix = Array.from({ length: m }, () => new Array(n).fill(0.0));
  const altCRs: Record<string, number> = {};
  const altMatricesPref = preference_data.alternatives_matrices || {};

  for (let j = 0; j < n; j++) {
    const cidStr = String(criteria_ids[j]);
    let altMatrix: number[][];

    if (cidStr in altMatricesPref) {
      altMatrix = altMatricesPref[cidStr].map((row: any) => [...row]);
    } else {
      altMatrix = Array.from({ length: m }, () => new Array(m).fill(1.0));
      const isBenefit = criteria_types[j] === 'benefit';
      for (let r = 0; r < m; r++) {
        const valR = matrix_data[r][j];
        for (let c = 0; c < m; c++) {
          const valC = matrix_data[c][j];
          altMatrix[r][c] = map_ratio_to_saaty(valR, valC, isBenefit);
        }
      }
    }

    // Enforce reciprocal
    for (let r = 0; r < m; r++) {
      altMatrix[r][r] = 1.0;
      for (let c = r + 1; c < m; c++) {
        if (altMatrix[r][c] === 0) altMatrix[r][c] = 1.0;
        altMatrix[c][r] = 1.0 / altMatrix[r][c];
      }
    }

    const altRes = calculate_geometric_mean_weights(altMatrix);
    for (let r = 0; r < m; r++) {
      normMatrix[r][j] = altRes.weights[r];
    }
    altCRs[cidStr] = altRes.cr;
  }

  const globalScores = new Array(m).fill(0);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      globalScores[i] += normMatrix[i][j] * critWeights[j];
    }
  }

  const ranks = getRanks(globalScores, true);

  return {
    weights: critWeights,
    normalized_matrix: normMatrix,
    global_scores: globalScores,
    ranks,
    criteria_success: critSuccess,
    consistency_xi: xi,
    alternatives_cr: altCRs
  };
}

// --- 3. solve_bwt ---

export function interpolate_bisection(
  val: number,
  colMin: number,
  colMax: number,
  x05: number,
  isBenefit: boolean
): number {
  if (colMax === colMin) return 1.0;

  // Safeguard bounds
  const x05Clean = Math.max(colMin + 1e-9, Math.min(colMax - 1e-9, x05));
  const valClean = Math.max(colMin, Math.min(colMax, val));

  if (isBenefit) {
    if (valClean <= x05Clean) {
      const denom = x05Clean - colMin;
      return 0.5 * (valClean - colMin) / (denom || 1);
    } else {
      const denom = colMax - x05Clean;
      return 0.5 + 0.5 * (valClean - x05Clean) / (denom || 1);
    }
  } else {
    if (valClean <= x05Clean) {
      const denom = x05Clean - colMin;
      return 1.0 - 0.5 * (valClean - colMin) / (denom || 1);
    } else {
      const denom = colMax - x05Clean;
      return 0.5 * (colMax - valClean) / (denom || 1);
    }
  }
}

export function solve_bwt_weights_lp(
  n: number,
  bestIdx: number,
  worstIdx: number,
  bestToOthers: number[],
  othersToWorst: number[]
) {
  return solve_bwm_weights_lp(n, bestIdx, worstIdx, bestToOthers, othersToWorst);
}

export function solve_bwt(
  matrix_data: number[][],
  criteria_types: string[],
  preference_data: any,
  criteria_ids: number[],
  alternatives_ids: number[]
) {
  const m = alternatives_ids.length;
  const n = criteria_ids.length;

  let bestIdx = parseInt(preference_data.best_idx);
  if (!isNaN(bestIdx) && bestIdx < n) bestIdx = bestIdx;
  else bestIdx = 0;

  let worstIdx = parseInt(preference_data.worst_idx);
  if (!isNaN(worstIdx) && worstIdx < n) worstIdx = worstIdx;
  else worstIdx = n - 1;

  let bestToOthers = preference_data.best_to_others || [];
  if (bestToOthers.length !== n) bestToOthers = new Array(n).fill(1.0);
  else bestToOthers = bestToOthers.map(Number);

  let othersToWorst = preference_data.others_to_worst || [];
  if (othersToWorst.length !== n) othersToWorst = new Array(n).fill(1.0);
  else othersToWorst = othersToWorst.map(Number);

  const critRes = solve_bwt_weights_lp(n, bestIdx, worstIdx, bestToOthers, othersToWorst);
  const critWeights = critRes.weights;
  const xi = critRes.xi;
  const critSuccess = critRes.success;

  // Alternative Priorities via Bisection
  const normMatrix = Array.from({ length: m }, () => new Array(n).fill(0.0));
  const bisectionMidpoints = preference_data.bisection_midpoints || {};

  for (let j = 0; j < n; j++) {
    const cidStr = String(criteria_ids[j]);
    const colValues = matrix_data.map(row => row[j]);
    const colMin = Math.min(...colValues);
    const colMax = Math.max(...colValues);

    const defaultMid = (colMin + colMax) / 2.0;
    let x05 = cidStr in bisectionMidpoints ? parseFloat(bisectionMidpoints[cidStr]) : defaultMid;
    if (isNaN(x05)) x05 = defaultMid;

    const isBenefit = criteria_types[j] === 'benefit';
    for (let r = 0; r < m; r++) {
      normMatrix[r][j] = interpolate_bisection(matrix_data[r][j], colMin, colMax, x05, isBenefit);
    }
  }

  const globalScores = new Array(m).fill(0);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      globalScores[i] += normMatrix[i][j] * critWeights[j];
    }
  }

  const ranks = getRanks(globalScores, true);

  return {
    weights: critWeights,
    normalized_matrix: normMatrix,
    global_scores: globalScores,
    ranks,
    criteria_success: critSuccess,
    consistency_xi: xi
  };
}

// --- 4. solve_macbeth ---

export function solve_macbeth_lp(comparisonMatrix: number[][]): { weights: number[]; success: boolean } {
  const n = comparisonMatrix.length;
  if (n <= 1) {
    return { weights: new Array(n).fill(1.0), success: true };
  }

  // Objective: Maximize delta => Minimize -delta
  // Variables: s_0, ..., s_{n-1}, delta (n + 1 variables)
  const objective = new Array(n + 1).fill(0);
  objective[n] = -1.0;

  // Determine levels net preference to identify best and worst levels
  const netPref = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const val = comparisonMatrix[i][j];
      if (val > 0) {
        netPref[i]++;
        netPref[j]--;
      } else if (val < 0) {
        netPref[i]--;
        netPref[j]++;
      }
    }
  }

  let bestIdx = 0;
  let worstIdx = 0;
  for (let i = 1; i < n; i++) {
    if (netPref[i] > netPref[bestIdx]) bestIdx = i;
    if (netPref[i] < netPref[worstIdx]) worstIdx = i;
  }
  if (bestIdx === worstIdx) {
    worstIdx = bestIdx === n - 1 ? 0 : bestIdx + 1;
  }

  const constraints: Constraint[] = [];

  // s_best = 1
  const lhsBest = new Array(n + 1).fill(0);
  lhsBest[bestIdx] = 1.0;
  constraints.push({ lhs: lhsBest, type: '=', rhs: 1.0 });

  // s_worst = 0
  const lhsWorst = new Array(n + 1).fill(0);
  lhsWorst[worstIdx] = 1.0;
  constraints.push({ lhs: lhsWorst, type: '=', rhs: 0.0 });

  // Bounds s_i <= 1
  for (let i = 0; i < n; i++) {
    const lhsBound = new Array(n + 1).fill(0);
    lhsBound[i] = 1.0;
    constraints.push({ lhs: lhsBound, type: '<=', rhs: 1.0 });
  }

  // Comparison conditions
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const val = comparisonMatrix[i][j];
      if (val === 0) {
        // s_i - s_j = 0
        const lhsEq = new Array(n + 1).fill(0);
        lhsEq[i] = 1.0;
        lhsEq[j] = -1.0;
        constraints.push({ lhs: lhsEq, type: '=', rhs: 0.0 });
      } else if (val > 0) {
        // s_i - s_j >= val * delta => s_j - s_i + val * delta <= 0
        const lhsIneq = new Array(n + 1).fill(0);
        lhsIneq[i] = -1.0;
        lhsIneq[j] = 1.0;
        lhsIneq[n] = Math.round(val);
        constraints.push({ lhs: lhsIneq, type: '<=', rhs: 0.0 });
      }
    }
  }

  // delta >= 0.001 => -delta <= -0.001
  const lhsDelta = new Array(n + 1).fill(0);
  lhsDelta[n] = -1.0;
  constraints.push({ lhs: lhsDelta, type: '<=', rhs: -0.001 });

  const res = solveLP(objective, true, constraints);
  if (res.success) {
    let scores = res.solution.slice(0, n);
    scores = scores.map(s => Math.max(0, Math.min(1, s)));
    const sum = scores.reduce((a, b) => a + b, 0);
    const weights = sum > 0 ? scores.map(s => s / sum) : new Array(n).fill(1 / n);
    return { weights, success: true };
  } else {
    // Fallback based on net preferences
    const minNet = Math.min(...netPref);
    const scores = netPref.map(p => p - minNet);
    const sum = scores.reduce((a, b) => a + b, 0);
    const weights = sum > 0 ? scores.map(s => s / sum) : new Array(n).fill(1 / n);
    return { weights, success: false };
  }
}

export function get_macbeth_scores(mat: number[][] | null, n: number, isBenefit: boolean): number[] {
  if (!mat) {
    return Array.from({ length: n }, (_, i) => {
      return isBenefit ? i / (n - 1) : (n - 1 - i) / (n - 1);
    });
  }

  // Objective: Maximize delta => Minimize -delta
  const objective = new Array(n + 1).fill(0);
  objective[n] = -1.0;

  const worstIdx = isBenefit ? 0 : n - 1;
  const bestIdx = isBenefit ? n - 1 : 0;

  const constraints: Constraint[] = [];

  // s_best = 1
  const lhsBest = new Array(n + 1).fill(0);
  lhsBest[bestIdx] = 1.0;
  constraints.push({ lhs: lhsBest, type: '=', rhs: 1.0 });

  // s_worst = 0
  const lhsWorst = new Array(n + 1).fill(0);
  lhsWorst[worstIdx] = 1.0;
  constraints.push({ lhs: lhsWorst, type: '=', rhs: 0.0 });

  // s_i <= 1
  for (let i = 0; i < n; i++) {
    const lhsBound = new Array(n + 1).fill(0);
    lhsBound[i] = 1.0;
    constraints.push({ lhs: lhsBound, type: '<=', rhs: 1.0 });
  }

  // Comparison conditions
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const val = mat[i][j];
      if (val === 0) {
        const lhsEq = new Array(n + 1).fill(0);
        lhsEq[i] = 1.0;
        lhsEq[j] = -1.0;
        constraints.push({ lhs: lhsEq, type: '=', rhs: 0.0 });
      } else if (val > 0) {
        const lhsIneq = new Array(n + 1).fill(0);
        lhsIneq[i] = -1.0;
        lhsIneq[j] = 1.0;
        lhsIneq[n] = Math.round(val);
        constraints.push({ lhs: lhsIneq, type: '<=', rhs: 0.0 });
      }
    }
  }

  // delta >= 0.001 => -delta <= -0.001
  const lhsDelta = new Array(n + 1).fill(0);
  lhsDelta[n] = -1.0;
  constraints.push({ lhs: lhsDelta, type: '<=', rhs: -0.001 });

  const res = solveLP(objective, true, constraints);
  if (res.success) {
    const scores = res.solution.slice(0, n);
    return scores.map(s => Math.max(0, Math.min(1, s)));
  } else {
    return Array.from({ length: n }, (_, i) => {
      return isBenefit ? i / (n - 1) : (n - 1 - i) / (n - 1);
    });
  }
}

// linear interpolation function (similar to R's approx)
function approx(x: number[], y: number[], xout: number): number {
  const n = x.length;
  if (xout <= x[0]) return y[0];
  if (xout >= x[n - 1]) return y[n - 1];

  for (let i = 0; i < n - 1; i++) {
    if (xout >= x[i] && xout <= x[i + 1]) {
      const denom = x[i + 1] - x[i];
      if (denom === 0) return y[i];
      const t = (xout - x[i]) / denom;
      return y[i] + t * (y[i + 1] - y[i]);
    }
  }
  return y[0];
}

export function solve_macbeth(
  matrix_data: number[][],
  criteria_types: string[],
  preference_data: any,
  criteria_ids: number[],
  alternatives_ids: number[]
) {
  const m = alternatives_ids.length;
  const n = criteria_ids.length;

  let critMatrix: number[][];
  if (preference_data && preference_data.criteria_matrix) {
    critMatrix = preference_data.criteria_matrix.map((row: any) => [...row]);
  } else {
    critMatrix = Array.from({ length: n }, () => new Array(n).fill(1.0));
  }

  const critRes = solve_macbeth_lp(critMatrix);
  const critWeights = critRes.weights;
  const critSuccess = critRes.success;

  const normMatrix = Array.from({ length: m }, () => new Array(n).fill(0.0));
  const levelsSuccess: Record<string, boolean> = {};
  const levelsMatricesPref = (preference_data && preference_data.levels_matrices) || {};

  for (let j = 0; j < n; j++) {
    const cidStr = String(criteria_ids[j]);
    const colValues = matrix_data.map(row => row[j]);
    const colMin = Math.min(...colValues);
    const colMax = Math.max(...colValues);

    // 5 Macbeth levels
    const levels = Array.from({ length: 5 }, (_, i) => colMin + (colMax - colMin) * (i / 4));

    let levelMatrix = null;
    if (cidStr in levelsMatricesPref) {
      levelMatrix = levelsMatricesPref[cidStr];
      levelsSuccess[cidStr] = true;
    } else {
      levelsSuccess[cidStr] = true;
    }

    const scoresLevels = get_macbeth_scores(levelMatrix, 5, criteria_types[j] === 'benefit');

    for (let r = 0; r < m; r++) {
      const val = matrix_data[r][j];
      if (colMax === colMin) {
        normMatrix[r][j] = 1.0;
      } else {
        normMatrix[r][j] = approx(levels, scoresLevels, val);
      }
    }
  }

  const globalScores = new Array(m).fill(0);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      globalScores[i] += normMatrix[i][j] * critWeights[j];
    }
  }

  const ranks = getRanks(globalScores, true);

  return {
    weights: critWeights,
    normalized_matrix: normMatrix,
    global_scores: globalScores,
    ranks,
    criteria_success: critSuccess,
    levels_success: levelsSuccess
  };
}

// --- 5. solve_electre ---

export function solve_electre(
  matrix_data: number[][],
  criteria_types: string[],
  preference_data: any,
  criteria_ids: number[],
  alternatives_ids: number[]
) {
  const m = alternatives_ids.length;
  const n = criteria_ids.length;

  const version = preference_data.electre_version || 'I';

  // weights elicitation
  let weights = new Array(n).fill(1 / n);
  if (version !== 'IV') {
    const scores = preference_data.weights || {};
    let totalScore = 0.0;
    const wRaw = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      const cid = String(criteria_ids[i]);
      const s = cid in scores ? parseFloat(scores[cid]) : 10.0;
      wRaw[i] = s;
      totalScore += s;
    }
    weights = totalScore > 0 ? wRaw.map(x => x / totalScore) : new Array(n).fill(1 / n);
  }

  // ranges
  const ranges = new Array(n).fill(1.0);
  for (let j = 0; j < n; j++) {
    const col = matrix_data.map(row => row[j]);
    const r = Math.max(...col) - Math.min(...col);
    ranges[j] = r > 0 ? r : 1.0;
  }

  // thresholds
  const q = new Array(n).fill(0.0);
  const p = new Array(n).fill(1e-9);
  const v = new Array(n).fill(Infinity);
  const thresholdsPref = preference_data.thresholds || {};

  for (let j = 0; j < n; j++) {
    const cidStr = String(criteria_ids[j]);
    if (cidStr in thresholdsPref) {
      const t = thresholdsPref[cidStr];
      if ('q' in t) q[j] = parseFloat(t.q);
      if ('p' in t) p[j] = parseFloat(t.p);
      if ('v' in t) v[j] = parseFloat(t.v);
    }
  }

  // Normalize Matrix (Benefit mapping)
  const normMatrix = Array.from({ length: m }, () => new Array(n).fill(0.0));
  for (let j = 0; j < n; j++) {
    const col = matrix_data.map(row => row[j]);
    const colMin = Math.min(...col);
    const colMax = Math.max(...col);
    const denom = colMax - colMin || 1.0;

    for (let i = 0; i < m; i++) {
      if (criteria_types[j] === 'benefit') {
        normMatrix[i][j] = (matrix_data[i][j] - colMin) / denom;
      } else {
        normMatrix[i][j] = (colMax - matrix_data[i][j]) / denom;
      }
    }
  }

  const extraData: any = {};
  let globalScores = new Array(m).fill(0.0);
  let ranks = new Array(m).fill(1);

  if (version === 'I' || version === 'IS') {
    const concordance = Array.from({ length: m }, () => new Array(m).fill(0.0));
    const discordance = Array.from({ length: m }, () => new Array(m).fill(0.0));

    const cThreshold = preference_data.concordance_threshold !== undefined ? parseFloat(preference_data.concordance_threshold) : 0.6;
    const dThreshold = preference_data.discordance_threshold !== undefined ? parseFloat(preference_data.discordance_threshold) : 0.4;

    for (let a = 0; a < m; a++) {
      for (let b = 0; b < m; b++) {
        if (a === b) continue;
        let cSum = 0.0;
        let maxDisc = 0.0;

        for (let j = 0; j < n; j++) {
          const diff = normMatrix[a][j] - normMatrix[b][j];
          if (version === 'I') {
            if (diff >= 0) {
              cSum += weights[j];
            } else {
              const val = -diff;
              if (val > maxDisc) maxDisc = val;
            }
          } else { // IS
            const normQ = q[j] / ranges[j];
            const normP = p[j] / ranges[j];
            const normV = v[j] / ranges[j];

            if (diff >= -normQ) {
              cSum += weights[j];
            } else if (diff < -normP) {
              // cSum += 0
            } else {
              cSum += weights[j] * (normP + diff) / (normP - normQ);
            }

            if (diff < -normV) {
              maxDisc = 1.0; // vetoed
            } else {
              const val = -diff;
              if (val > maxDisc) maxDisc = val;
            }
          }
        }
        concordance[a][b] = cSum;
        discordance[a][b] = maxDisc;
      }
    }

    // Determine kernel
    // Outranking: concordance >= cThreshold and discordance <= dThreshold
    const outranks = Array.from({ length: m }, () => new Array(m).fill(false));
    for (let a = 0; a < m; a++) {
      for (let b = 0; b < m; b++) {
        if (a === b) continue;
        if (concordance[a][b] >= cThreshold - 1e-9 && discordance[a][b] <= dThreshold + 1e-9) {
          outranks[a][b] = true;
        }
      }
    }

    const inKernel = new Array(m).fill(true);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        if (i !== j && outranks[j][i]) {
          inKernel[i] = false;
          break;
        }
      }
    }

    const kernel = [];
    for (let i = 0; i < m; i++) {
      if (inKernel[i]) kernel.push(alternatives_ids[i]);
    }

    extraData.concordance = concordance;
    extraData.discordance = discordance;
    extraData.kernel = kernel;

    // Ranks based on number of alternatives dominated
    const netDominations = new Array(m).fill(0);
    for (let a = 0; a < m; a++) {
      let dom = 0;
      for (let b = 0; b < m; b++) {
        if (a !== b && outranks[a][b]) dom++;
      }
      netDominations[a] = dom;
    }
    ranks = getRanks(netDominations, true);
    globalScores = netDominations;

  } else if (version === 'II') {
    // ELECTRE II: Strong and Weak outranking relations
    const cStrong = preference_data.concordance_strong || 0.65;
    const cWeak = preference_data.concordance_weak || 0.5;
    const dStrong = preference_data.discordance_strong || 0.35;
    const dWeak = preference_data.discordance_weak || 0.5;

    const strongOutranks = Array.from({ length: m }, () => new Array(m).fill(false));
    for (let a = 0; a < m; a++) {
      for (let b = 0; b < m; b++) {
        if (a === b) continue;
        let cSum = 0.0;
        let maxDisc = 0.0;
        for (let j = 0; j < n; j++) {
          const diff = normMatrix[a][j] - normMatrix[b][j];
          if (diff >= 0) cSum += weights[j];
          else if (-diff > maxDisc) maxDisc = -diff;
        }
        if (cSum >= cStrong && maxDisc <= dStrong) {
          strongOutranks[a][b] = true;
        }
      }
    }

    // Rank by counting dominations
    const score = new Array(m).fill(0);
    for (let a = 0; a < m; a++) {
      for (let b = 0; b < m; b++) {
        if (strongOutranks[a][b]) score[a]++;
      }
    }
    ranks = getRanks(score, true);
    globalScores = score;

  } else if (version === 'TRI') {
    // ELECTRE TRI: Sorting alternatives into ordered categories
    const profilesList = preference_data.profiles || [];
    let profiles: number[][];

    if (profilesList.length === 0) {
      const kCategories = preference_data.num_categories || 3;
      profiles = Array.from({ length: kCategories - 1 }, (_, k) => {
        const prof = new Array(n).fill(0.0);
        for (let j = 0; j < n; j++) {
          const col = matrix_data.map(row => row[j]);
          const min = Math.min(...col);
          const max = Math.max(...col);
          prof[j] = min + (max - min) * ((k + 1) / kCategories);
        }
        return prof;
      });
    } else {
      profiles = profilesList.map((row: any) => [...row]);
    }

    const nProfiles = profiles.length;
    const lambda = preference_data.lambda_threshold || 0.65;

    const allocations = new Array(m).fill(1); // 1 = worst category

    for (let i = 0; i < m; i++) {
      // Compare alternative i against each profile h (from best to worst)
      // Profile 0 is worst, Profile nProfiles-1 is best
      let allocatedCategory = 1;
      for (let h = nProfiles - 1; h >= 0; h--) {
        const prof = profiles[h];
        let cSum = 0.0;
        let vetoed = false;

        for (let j = 0; j < n; j++) {
          // Benefit normalized values
          const valAlt = normMatrix[i][j];
          const valProf = (criteria_types[j] === 'benefit')
            ? (prof[j] - Math.min(...matrix_data.map(r => r[j]))) / (ranges[j] || 1)
            : (Math.max(...matrix_data.map(r => r[j])) - prof[j]) / (ranges[j] || 1);

          const diff = valAlt - valProf;
          const normQ = q[j] / ranges[j];
          const normP = p[j] / ranges[j];
          const normV = v[j] / ranges[j];

          if (diff >= -normQ) {
            cSum += weights[j];
          } else if (diff < -normP) {
            // zero
          } else {
            cSum += weights[j] * (normP + diff) / (normP - normQ);
          }

          if (diff < -normV) {
            vetoed = true;
          }
        }

        const outranks = (cSum >= lambda - 1e-9) && !vetoed;
        if (outranks) {
          allocatedCategory = h + 2; // Category is profile index + 2
          break;
        }
      }
      allocations[i] = allocatedCategory;
    }

    // Assign score for sorting representation
    const sortingScores = allocations.map((c, i) => c * 100.0 + normMatrix[i].reduce((a, b) => a + b, 0));
    ranks = getRanks(sortingScores, true);
    globalScores = allocations;

    extraData.allocations = allocations;
    extraData.profiles = profiles;
  } else {
    // Basic fallback ranking
    globalScores = normMatrix.map(row => row.reduce((sum, val) => sum + val, 0));
    ranks = getRanks(globalScores, true);
  }

  return {
    ranks,
    global_scores: globalScores,
    extra: extraData
  };
}

// --- 6. solve_promethee ---

export function solve_promethee(
  matrix_data: number[][],
  criteria_types: string[],
  preference_data: any,
  criteria_ids: number[],
  alternatives_ids: number[]
) {
  const m = alternatives_ids.length;
  const n = criteria_ids.length;

  const version = preference_data.promethee_version || 'II';

  // Weights
  const scores = preference_data.weights || {};
  const wRaw = new Array(n).fill(0);
  let totalScore = 0.0;
  for (let i = 0; i < n; i++) {
    const cid = String(criteria_ids[i]);
    const s = cid in scores ? parseFloat(scores[cid]) : 10.0;
    wRaw[i] = s;
    totalScore += s;
  }
  const weights = totalScore > 0 ? wRaw.map(x => x / totalScore) : new Array(n).fill(1 / n);

  // Ranges
  const ranges = new Array(n).fill(1.0);
  for (let j = 0; j < n; j++) {
    const col = matrix_data.map(row => row[j]);
    const r = Math.max(...col) - Math.min(...col);
    ranges[j] = r > 0 ? r : 1.0;
  }

  // Preference Functions
  const functionPref = preference_data.functions || {};
  const fnTypes = new Array(n).fill('usual');
  const fnQs = new Array(n).fill(0.0);
  const fnPs = new Array(n).fill(0.0);

  for (let j = 0; j < n; j++) {
    const cidStr = String(criteria_ids[j]);
    if (cidStr in functionPref) {
      const fn = functionPref[cidStr];
      fnTypes[j] = fn.type || 'usual';
      fnQs[j] = fn.q !== undefined ? parseFloat(fn.q) : 0.0;
      fnPs[j] = fn.p !== undefined ? parseFloat(fn.p) : ranges[j];
    } else {
      fnPs[j] = ranges[j];
    }
  }

  function getPreferenceValue(diff: number, j: number): number {
    if (diff <= 0) return 0.0;
    const ftype = fnTypes[j];
    const qVal = fnQs[j];
    const pVal = fnPs[j];

    if (ftype === 'usual') {
      return 1.0;
    } else if (ftype === 'linear') {
      if (diff <= qVal) return 0.0;
      if (diff > pVal) return 1.0;
      const denom = pVal - qVal;
      return denom > 0 ? (diff - qVal) / denom : 1.0;
    } else {
      return diff > 0 ? 1.0 : 0.0;
    }
  }

  // Global Preference Index
  const pi = Array.from({ length: m }, () => new Array(m).fill(0.0));
  for (let a = 0; a < m; a++) {
    for (let b = 0; b < m; b++) {
      if (a === b) continue;
      let pSum = 0.0;
      for (let j = 0; j < n; j++) {
        const valA = matrix_data[a][j];
        const valB = matrix_data[b][j];
        const diff = criteria_types[j] === 'benefit' ? valA - valB : valB - valA;
        pSum += weights[j] * getPreferenceValue(diff, j);
      }
      pi[a][b] = pSum;
    }
  }

  // Flows
  const phiPlus = new Array(m).fill(0.0);
  const phiMinus = new Array(m).fill(0.0);
  const denom = m > 1 ? m - 1 : 1.0;

  for (let i = 0; i < m; i++) {
    let sumPlus = 0;
    let sumMinus = 0;
    for (let j = 0; j < m; j++) {
      sumPlus += pi[i][j];
      sumMinus += pi[j][i];
    }
    phiPlus[i] = sumPlus / denom;
    phiMinus[i] = sumMinus / denom;
  }

  const phi = phiPlus.map((p, i) => p - phiMinus[i]);

  let globalScores = [...phi];
  let ranks = new Array(m).fill(1);
  const extraData: any = {};

  if (version === 'II') {
    ranks = getRanks(phi, true);
  } else if (version === 'I') {
    ranks = getRanks(phi, true); // display rank
    // Build relations
    const relations = [];
    for (let a = 0; a < m; a++) {
      for (let b = 0; b < m; b++) {
        if (a === b) continue;
        let type = 'incomparable';
        if (
          (phiPlus[a] > phiPlus[b] && phiMinus[a] < phiMinus[b]) ||
          (phiPlus[a] === phiPlus[b] && phiMinus[a] < phiMinus[b]) ||
          (phiPlus[a] > phiPlus[b] && phiMinus[a] === phiMinus[b])
        ) {
          type = 'preferred';
        } else if (phiPlus[a] === phiPlus[b] && phiMinus[a] === phiMinus[b]) {
          type = 'indifferent';
        }
        relations.push({ from: alternatives_ids[a], to: alternatives_ids[b], type });
      }
    }
    extraData.relations = relations;
  } else if (version === 'V') {
    // Portfolio Selection under constraints (Integer Binary Omit Optimization)
    const costsPref = preference_data.costs || {};
    const costs = new Array(m).fill(0.0);
    for (let i = 0; i < m; i++) {
      const aidStr = String(alternatives_ids[i]);
      costs[i] = aidStr in costsPref ? parseFloat(costsPref[aidStr]) : 100.0;
    }

    const sumCost = costs.reduce((a, b) => a + b, 0);
    const budget = preference_data.budget !== undefined ? parseFloat(preference_data.budget) : sumCost / 2.0;

    // LP Objective: Maximize sum(phi_i * x_i) => Minimize sum(-phi_i * x_i)
    const lpObjective = phi.map(x => -x);

    // Constraint: sum(cost_i * x_i) <= budget
    const constraints: Constraint[] = [
      { lhs: [...costs], type: '<=', rhs: budget }
    ];

    const res = solveBinaryLP(lpObjective, true, constraints);
    const portfolioSelection = new Array(m).fill(0);
    const optIndices: number[] = [];

    if (res.success) {
      for (let i = 0; i < m; i++) {
        portfolioSelection[i] = Math.round(res.solution[i]);
        if (portfolioSelection[i] === 1) {
          optIndices.push(alternatives_ids[i]);
        }
      }
    }

    for (let i = 0; i < m; i++) {
      ranks[i] = portfolioSelection[i] === 1 ? 1 : 2;
    }

    extraData.costs = costs;
    extraData.budget = budget;
    extraData.selected_portfolio = optIndices;
    extraData.portfolio_selection = portfolioSelection;

  } else {
    ranks = getRanks(phi, true);
  }

  // Normalized consequences matrix for outputs
  const normMatrix = Array.from({ length: m }, () => new Array(n).fill(0.0));
  for (let j = 0; j < n; j++) {
    const col = matrix_data.map(row => row[j]);
    const min = Math.min(...col);
    const max = Math.max(...col);
    const d = max - min || 1.0;
    for (let i = 0; i < m; i++) {
      if (criteria_types[j] === 'benefit') {
        normMatrix[i][j] = (matrix_data[i][j] - min) / d;
      } else {
        normMatrix[i][j] = (max - matrix_data[i][j]) / d;
      }
    }
  }

  return {
    phi_plus: phiPlus,
    phi_minus: phiMinus,
    global_scores: globalScores,
    ranks,
    normalized_matrix: normMatrix,
    extra: extraData
  };
}

// --- 7. solve_smarts_smarter ---

export function calculate_roc_weights(n: number): number[] {
  if (n <= 0) return [];
  const weights = new Array(n).fill(0.0);
  for (let i = 1; i <= n; i++) {
    let sum = 0.0;
    for (let k = i; k <= n; k++) {
      sum += 1.0 / k;
    }
    weights[i - 1] = sum / n;
  }
  return weights;
}

export function normalize_linear(mat: number[][], criteriaTypes: string[]): number[][] {
  const m = mat.length;
  if (m === 0) return [];
  const n = mat[0].length;
  const normMatrix = Array.from({ length: m }, () => new Array(n).fill(0.0));

  for (let j = 0; j < n; j++) {
    const col = mat.map(row => row[j]);
    const colMax = Math.max(...col);
    const colMin = Math.min(...col);
    const denom = colMax - colMin || 1.0;

    for (let i = 0; i < m; i++) {
      if (criteriaTypes[j] === 'benefit') {
        normMatrix[i][j] = (mat[i][j] - colMin) / denom;
      } else {
        normMatrix[i][j] = (colMax - mat[i][j]) / denom;
      }
    }
  }
  return normMatrix;
}

export function solve_smarts_smarter(
  matrix_data: number[][],
  criteria_types: string[],
  preference_data: any,
  criteria_ids: number[],
  method: 'smarts' | 'smarter'
) {
  const m = matrix_data.length;
  const n = criteria_ids.length;

  let weights = new Array(n).fill(0.0);

  if (method === 'smarts') {
    const scores = preference_data.weights || {};
    let totalScore = 0.0;
    for (let i = 0; i < n; i++) {
      const cid = String(criteria_ids[i]);
      const s = cid in scores ? parseFloat(scores[cid]) : 10.0;
      weights[i] = s;
      totalScore += s;
    }
    weights = totalScore > 0 ? weights.map(x => x / totalScore) : new Array(n).fill(1 / n);
  } else if (method === 'smarter') {
    const ranksOrder = preference_data.ranks || [];
    const rocW = calculate_roc_weights(n);
    for (let i = 0; i < n; i++) {
      const cid = criteria_ids[i];
      const rankIdx = ranksOrder.indexOf(cid);
      const pos = rankIdx !== -1 ? rankIdx : n - 1;
      weights[i] = rocW[pos];
    }
  } else {
    weights = new Array(n).fill(1 / n);
  }

  const normMatrix = normalize_linear(matrix_data, criteria_types);

  const globalScores = new Array(m).fill(0);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      globalScores[i] += normMatrix[i][j] * weights[j];
    }
  }

  const ranks = getRanks(globalScores, true);

  return {
    weights,
    normalized_matrix: normMatrix,
    global_scores: globalScores,
    ranks
  };
}

// --- 8. solve_topsis ---

export function solve_topsis(
  matrix_data: number[][],
  criteria_types: string[],
  preference_data: any,
  criteria_ids: number[],
  alternatives_ids: number[]
) {
  const m = alternatives_ids.length;
  const n = criteria_ids.length;

  // Weights
  const scores = preference_data.weights || {};
  let totalScore = 0.0;
  const wRaw = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    const cid = String(criteria_ids[i]);
    const s = cid in scores ? parseFloat(scores[cid]) : 10.0;
    wRaw[i] = s;
    totalScore += s;
  }
  const weights = totalScore > 0 ? wRaw.map(x => x / totalScore) : new Array(n).fill(1 / n);

  // Vector Normalization
  const normMatrix = Array.from({ length: m }, () => new Array(n).fill(0.0));
  for (let j = 0; j < n; j++) {
    const col = matrix_data.map(row => row[j]);
    const normFactor = Math.sqrt(col.reduce((sum, val) => sum + val * val, 0));
    const factor = normFactor || 1.0;
    for (let i = 0; i < m; i++) {
      normMatrix[i][j] = matrix_data[i][j] / factor;
    }
  }

  // Weighted Matrix
  const weightedMatrix = normMatrix.map(row => row.map((val, j) => val * weights[j]));

  // Ideal Solutions
  const idealPositive = new Array(n).fill(0.0);
  const idealNegative = new Array(n).fill(0.0);
  for (let j = 0; j < n; j++) {
    const col = weightedMatrix.map(row => row[j]);
    if (criteria_types[j] === 'benefit') {
      idealPositive[j] = Math.max(...col);
      idealNegative[j] = Math.min(...col);
    } else {
      idealPositive[j] = Math.min(...col);
      idealNegative[j] = Math.max(...col);
    }
  }

  // Distances
  const distancePositive = new Array(m).fill(0.0);
  const distanceNegative = new Array(m).fill(0.0);
  for (let i = 0; i < m; i++) {
    let sumPos = 0;
    let sumNeg = 0;
    for (let j = 0; j < n; j++) {
      const diffPos = weightedMatrix[i][j] - idealPositive[j];
      const diffNeg = weightedMatrix[i][j] - idealNegative[j];
      sumPos += diffPos * diffPos;
      sumNeg += diffNeg * diffNeg;
    }
    distancePositive[i] = Math.sqrt(sumPos);
    distanceNegative[i] = Math.sqrt(sumNeg);
  }

  // Closeness Coefficient
  const closeness = new Array(m).fill(0.0);
  for (let i = 0; i < m; i++) {
    const denom = distancePositive[i] + distanceNegative[i];
    closeness[i] = denom === 0 ? 0.5 : distanceNegative[i] / denom;
  }

  const ranks = getRanks(closeness, true);

  return {
    weights,
    normalized_matrix: normMatrix,
    global_scores: closeness,
    ranks,
    distance_positive: distancePositive,
    distance_negative: distanceNegative
  };
}

// --- 9. solve_vikor ---

export function solve_vikor(
  matrix_data: number[][],
  criteria_types: string[],
  preference_data: any,
  criteria_ids: number[],
  alternatives_ids: number[]
) {
  const m = alternatives_ids.length;
  const n = criteria_ids.length;

  // Weights
  const scores = preference_data.weights || {};
  let totalScore = 0.0;
  const wRaw = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    const cid = String(criteria_ids[i]);
    const s = cid in scores ? parseFloat(scores[cid]) : 10.0;
    wRaw[i] = s;
    totalScore += s;
  }
  const weights = totalScore > 0 ? wRaw.map(x => x / totalScore) : new Array(n).fill(1 / n);

  const v = preference_data.v !== undefined ? parseFloat(preference_data.v) : 0.5;

  const fStar = new Array(n).fill(0.0);
  const fMinus = new Array(n).fill(0.0);
  for (let j = 0; j < n; j++) {
    const col = matrix_data.map(row => row[j]);
    if (criteria_types[j] === 'benefit') {
      fStar[j] = Math.max(...col);
      fMinus[j] = Math.min(...col);
    } else {
      fStar[j] = Math.min(...col);
      fMinus[j] = Math.max(...col);
    }
  }

  const S = new Array(m).fill(0.0);
  const R = new Array(m).fill(0.0);
  for (let i = 0; i < m; i++) {
    const terms = new Array(n).fill(0.0);
    for (let j = 0; j < n; j++) {
      const denom = fStar[j] - fMinus[j];
      terms[j] = denom === 0 ? 0.0 : weights[j] * (fStar[j] - matrix_data[i][j]) / denom;
    }
    S[i] = terms.reduce((a, b) => a + b, 0);
    R[i] = Math.max(...terms);
  }

  const sStar = Math.min(...S);
  const sMinus = Math.max(...S);
  const rStar = Math.min(...R);
  const rMinus = Math.max(...R);

  const Q = new Array(m).fill(0.0);
  for (let i = 0; i < m; i++) {
    const sTerm = sMinus - sStar > 0 ? (S[i] - sStar) / (sMinus - sStar) : 0.0;
    const rTerm = rMinus - rStar > 0 ? (R[i] - rStar) / (rMinus - rStar) : 0.0;
    Q[i] = v * sTerm + (1 - v) * rTerm;
  }

  // Ranks based on Q (ascending order: smaller Q is better)
  const ranks = getRanks(Q, false);

  // Normalized matrix for outputs
  const normMatrix = Array.from({ length: m }, () => new Array(n).fill(0.0));
  for (let j = 0; j < n; j++) {
    const denom = fStar[j] - fMinus[j] || 1.0;
    for (let i = 0; i < m; i++) {
      if (criteria_types[j] === 'benefit') {
        normMatrix[i][j] = (matrix_data[i][j] - fMinus[j]) / denom;
      } else {
        normMatrix[i][j] = (fMinus[j] - matrix_data[i][j]) / denom;
      }
    }
  }

  return {
    weights,
    normalized_matrix: normMatrix,
    global_scores: Q,
    ranks,
    S,
    R,
    v
  };
}
