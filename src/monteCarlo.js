import {
  solve_topsis,
  solve_vikor,
  solve_electre,
  solve_promethee,
  interpolate_bisection,
  get_macbeth_scores,
  normalize_linear
} from './solvers.js';

function approx(x, y, xout) {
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

function getRanks(scores, descending = true) {
  const n = scores.length;
  const indices = Array.from({ length: n }, (_, i) => i);
  indices.sort((a, b) => {
    const scoreA = scores[a];
    const scoreB = scores[b];
    if (Math.abs(scoreA - scoreB) > 1e-9) {
      return descending ? scoreB - scoreA : scoreA - scoreB;
    }
    return a - b;
  });
  const ranks = new Array(n);
  for (let rank = 0; rank < n; rank++) {
    ranks[indices[rank]] = rank + 1;
  }
  return ranks;
}

export function run_monte_carlo(
  matrix_data,
  criteria_types,
  weights,
  variations_pct,
  num_simulations,
  method,
  preference_data,
  criteria_ids
) {
  const m = matrix_data.length;
  const n = criteria_ids.length;

  const mat = Array.from({ length: m }, (_, i) => [...matrix_data[i]]);

  const colMaxs = new Array(n).fill(-Infinity);
  const colMins = new Array(n).fill(Infinity);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < m; i++) {
      const val = mat[i][j];
      if (val > colMaxs[j]) colMaxs[j] = val;
      if (val < colMins[j]) colMins[j] = val;
    }
  }

  const ranges = new Array(n).fill(0);
  const deltas = new Array(n).fill(0);
  for (let j = 0; j < n; j++) {
    ranges[j] = colMaxs[j] - colMins[j];
    deltas[j] = (variations_pct[j] / 100.0) * ranges[j];
  }

  const bisectionMids = new Array(n).fill(0.0);
  const macbethLevelScores = [];

  if (method === 'bwt') {
    const mids = (preference_data && preference_data.bisection_midpoints) || {};
    for (let j = 0; j < n; j++) {
      const cidStr = String(criteria_ids[j]);
      const defaultMid = (colMins[j] + colMaxs[j]) / 2.0;
      let val = cidStr in mids ? parseFloat(mids[cidStr]) : defaultMid;
      if (isNaN(val)) val = defaultMid;
      bisectionMids[j] = val;
    }
  } else if (method === 'macbeth') {
    const levelsPref = (preference_data && preference_data.levels_matrices) || {};
    for (let j = 0; j < n; j++) {
      const cidStr = String(criteria_ids[j]);
      const isBenefit = criteria_types[j] === 'benefit';
      if (cidStr in levelsPref) {
        macbethLevelScores.push(get_macbeth_scores(levelsPref[cidStr], 5, isBenefit));
      } else {
        macbethLevelScores.push(get_macbeth_scores(null, 5, isBenefit));
      }
    }
  }

  const winnerCounts = new Array(m).fill(0);
  const rankCounts = Array.from({ length: m }, () => new Array(m).fill(0));
  const globalScoresSum = new Array(m).fill(0.0);

  for (let s = 0; s < num_simulations; s++) {
    const perturbed = Array.from({ length: m }, () => new Array(n).fill(0.0));
    for (let j = 0; j < n; j++) {
      const delta = deltas[j];
      for (let i = 0; i < m; i++) {
        const noise = (Math.random() * 2 - 1) * delta;
        let val = mat[i][j] + noise;
        val = Math.max(colMins[j], Math.min(colMaxs[j], val));
        perturbed[i][j] = val;
      }
    }

    let scores = [];
    let ranksIter = [];

    if (['topsis', 'vikor', 'electre', 'promethee'].includes(method)) {
      const weightsDict = {};
      for (let j = 0; j < n; j++) {
        weightsDict[String(criteria_ids[j])] = weights[j] * 100.0;
      }

      const prefCopy = preference_data ? { ...preference_data } : {};
      prefCopy.weights = weightsDict;

      const altIds = Array.from({ length: m }, (_, i) => i + 1);

      if (method === 'topsis') {
        const res = solve_topsis(perturbed, criteria_types, prefCopy, criteria_ids, altIds);
        scores = res.global_scores;
        ranksIter = res.ranks;
      } else if (method === 'vikor') {
        const res = solve_vikor(perturbed, criteria_types, prefCopy, criteria_ids, altIds);
        scores = res.global_scores;
        ranksIter = res.ranks;
      } else if (method === 'electre') {
        const res = solve_electre(perturbed, criteria_types, prefCopy, criteria_ids, altIds);
        scores = res.global_scores;
        ranksIter = res.ranks;
      } else {
        const res = solve_promethee(perturbed, criteria_types, prefCopy, criteria_ids, altIds);
        scores = res.global_scores;
        ranksIter = res.ranks;
      }
    } else {
      const normPerturbed = Array.from({ length: m }, () => new Array(n).fill(0.0));

      if (method === 'bwt') {
        for (let j = 0; j < n; j++) {
          const isBenefit = criteria_types[j] === 'benefit';
          const x05 = bisectionMids[j];
          for (let i = 0; i < m; i++) {
            normPerturbed[i][j] = interpolate_bisection(perturbed[i][j], colMins[j], colMaxs[j], x05, isBenefit);
          }
        }
      } else if (method === 'macbeth') {
        for (let j = 0; j < n; j++) {
          const colMin = colMins[j];
          const colMax = colMaxs[j];
          const levels = Array.from({ length: 5 }, (_, i) => colMin + (colMax - colMin) * (i / 4));
          const scoresLevels = macbethLevelScores[j];

          for (let i = 0; i < m; i++) {
            if (colMax === colMin) {
              normPerturbed[i][j] = 1.0;
            } else {
              normPerturbed[i][j] = approx(levels, scoresLevels, perturbed[i][j]);
            }
          }
        }
      } else {
        const tempNorm = normalize_linear(perturbed, criteria_types);
        for (let i = 0; i < m; i++) {
          for (let j = 0; j < n; j++) {
            normPerturbed[i][j] = tempNorm[i][j];
          }
        }
      }

      scores = new Array(m).fill(0.0);
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
          scores[i] += normPerturbed[i][j] * weights[j];
        }
      }
      ranksIter = getRanks(scores, true);
    }

    for (let i = 0; i < m; i++) {
      globalScoresSum[i] += scores[i];
      let rPos = ranksIter[i];
      rPos = Math.max(1, Math.min(m, rPos));
      rankCounts[i][rPos - 1]++;
      if (rPos === 1) {
        winnerCounts[i]++;
      }
    }
  }

  const probabilitiesFirst = winnerCounts.map(count => count / num_simulations);
  const rankProbabilities = rankCounts.map(row => row.map(count => count / num_simulations));
  const averageScores = globalScoresSum.map(sum => sum / num_simulations);

  const averageRanks = new Array(m).fill(0.0);
  for (let i = 0; i < m; i++) {
    let sumRanks = 0;
    for (let r = 0; r < m; r++) {
      sumRanks += (r + 1) * rankCounts[i][r];
    }
    averageRanks[i] = sumRanks / num_simulations;
  }

  return {
    first_place_probabilities: probabilitiesFirst,
    rank_probabilities: rankProbabilities,
    average_scores: averageScores,
    average_ranks: averageRanks,
    deltas
  };
}
