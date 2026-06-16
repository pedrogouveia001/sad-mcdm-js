export function solveLP(objective, minimize, constraints) {
  const nVars = objective.length;
  let m = constraints.length;

  // Clone constraints so we don't mutate input
  const cons = constraints.map(c => ({
    lhs: [...c.lhs],
    type: c.type,
    rhs: c.rhs
  }));

  // Ensure RHS is non-negative
  for (let i = 0; i < m; i++) {
    if (cons[i].rhs < 0) {
      cons[i].rhs = -cons[i].rhs;
      cons[i].lhs = cons[i].lhs.map(x => -x);
      if (cons[i].type === '<=') {
        cons[i].type = '>=';
      } else if (cons[i].type === '>=') {
        cons[i].type = '<=';
      }
    }
  }

  // Count slack, surplus, and artificial variables
  let nSlack = 0;
  let nSurplus = 0;
  let nArtificial = 0;
  for (let i = 0; i < m; i++) {
    if (cons[i].type === '<=') {
      nSlack++;
    } else if (cons[i].type === '>=') {
      nSurplus++;
      nArtificial++;
    } else if (cons[i].type === '=') {
      nArtificial++;
    }
  }

  const nTotalVars = nVars + nSlack + nSurplus + nArtificial;
  const hasArtificial = nArtificial > 0;

  function runSimplex(tableau, basis, objectiveRowIndex) {
    const rows = tableau.length;
    const cols = tableau[0].length;
    const maxIterations = 5000;

    for (let iter = 0; iter < maxIterations; iter++) {
      // 1. Find entering column (most negative value in objective row, using Bland's rule)
      let enterCol = -1;
      let minVal = -1e-9;
      for (let j = 0; j < cols - 1; j++) {
        const val = tableau[objectiveRowIndex][j];
        if (val < minVal) {
          minVal = val;
          enterCol = j;
        }
      }

      if (enterCol === -1) {
        return 'optimal';
      }

      // 2. Find leaving row (minimum ratio test, using Bland's rule)
      let leaveRow = -1;
      let minRatio = Infinity;
      for (let i = 0; i < rows; i++) {
        if (i === objectiveRowIndex) continue;
        const coef = tableau[i][enterCol];
        if (coef > 1e-9) {
          const ratio = tableau[i][cols - 1] / coef;
          if (ratio < minRatio - 1e-9) {
            minRatio = ratio;
            leaveRow = i;
          } else if (Math.abs(ratio - minRatio) < 1e-9 && leaveRow !== -1) {
            const currentBasisVar = basis[i];
            const candidateBasisVar = basis[leaveRow];
            if (currentBasisVar < candidateBasisVar) {
              leaveRow = i;
            }
          }
        }
      }

      if (leaveRow === -1) {
        return 'unbounded';
      }

      // 3. Pivot
      const pivotVal = tableau[leaveRow][enterCol];
      for (let j = 0; j < cols; j++) {
        tableau[leaveRow][j] /= pivotVal;
      }
      for (let i = 0; i < rows; i++) {
        if (i !== leaveRow) {
          const factor = tableau[i][enterCol];
          for (let j = 0; j < cols; j++) {
            tableau[i][j] -= factor * tableau[leaveRow][j];
          }
        }
      }

      // Update basis
      basis[leaveRow] = enterCol;
    }

    return 'max_iterations';
  }

  // PHASE 1
  let phase1Tableau = [];
  let basis = new Array(m).fill(-1);
  let slackIdx = nVars;
  let surplusIdx = nVars + nSlack;
  let artIdx = nVars + nSlack + nSurplus;

  if (hasArtificial) {
    const cols = nTotalVars + 1;
    for (let i = 0; i < m + 1; i++) {
      phase1Tableau.push(new Array(cols).fill(0));
    }

    let currentSlack = 0;
    let currentSurplus = 0;
    let currentArt = 0;

    for (let i = 0; i < m; i++) {
      const c = cons[i];
      for (let j = 0; j < nVars; j++) {
        phase1Tableau[i][j] = c.lhs[j];
      }
      phase1Tableau[i][cols - 1] = c.rhs;

      if (c.type === '<=') {
        const idx = slackIdx + currentSlack;
        phase1Tableau[i][idx] = 1;
        basis[i] = idx;
        currentSlack++;
      } else if (c.type === '>=') {
        const sIdx = surplusIdx + currentSurplus;
        const aIdx = artIdx + currentArt;
        phase1Tableau[i][sIdx] = -1;
        phase1Tableau[i][aIdx] = 1;
        basis[i] = aIdx;
        currentSurplus++;
        currentArt++;
      } else if (c.type === '=') {
        const aIdx = artIdx + currentArt;
        phase1Tableau[i][aIdx] = 1;
        basis[i] = aIdx;
        currentArt++;
      }
    }

    for (let j = artIdx; j < artIdx + nArtificial; j++) {
      phase1Tableau[m][j] = 1;
    }

    for (let i = 0; i < m; i++) {
      const basisVar = basis[i];
      if (basisVar >= artIdx) {
        for (let j = 0; j < cols; j++) {
          phase1Tableau[m][j] -= phase1Tableau[i][j];
        }
      }
    }

    const phase1Result = runSimplex(phase1Tableau, basis, m);
    if (phase1Result !== 'optimal') {
      return { success: false, solution: [], objectiveValue: 0, status: 'phase1_failed' };
    }

    const phase1Val = phase1Tableau[m][cols - 1];
    if (phase1Val > 1e-5) {
      return { success: false, solution: [], objectiveValue: 0, status: 'infeasible' };
    }

    for (let i = 0; i < m; i++) {
      if (basis[i] >= artIdx) {
        let pivotCol = -1;
        for (let j = 0; j < artIdx; j++) {
          if (Math.abs(phase1Tableau[i][j]) > 1e-9) {
            pivotCol = j;
            break;
          }
        }
        if (pivotCol !== -1) {
          const pivotVal = phase1Tableau[i][pivotCol];
          for (let j = 0; j < cols; j++) {
            phase1Tableau[i][j] /= pivotVal;
          }
          for (let r = 0; r < m + 1; r++) {
            if (r !== i) {
              const factor = phase1Tableau[r][pivotCol];
              for (let j = 0; j < cols; j++) {
                phase1Tableau[r][j] -= factor * phase1Tableau[i][j];
              }
            }
          }
          basis[i] = pivotCol;
        }
      }
    }
  } else {
    basis = [];
    for (let i = 0; i < m; i++) {
      basis.push(slackIdx + i);
    }
  }

  // PHASE 2
  const nPhase2Vars = nVars + nSlack + nSurplus;
  const p2Cols = nPhase2Vars + 1;
  const phase2Tableau = [];
  for (let i = 0; i < m + 1; i++) {
    phase2Tableau.push(new Array(p2Cols).fill(0));
  }

  if (hasArtificial) {
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < nPhase2Vars; j++) {
        phase2Tableau[i][j] = phase1Tableau[i][j];
      }
      phase2Tableau[i][p2Cols - 1] = phase1Tableau[i][p2Cols + nArtificial - 1];
    }
  } else {
    for (let i = 0; i < m; i++) {
      const c = cons[i];
      for (let j = 0; j < nVars; j++) {
        phase2Tableau[i][j] = c.lhs[j];
      }
      phase2Tableau[i][slackIdx + i] = 1;
      phase2Tableau[i][p2Cols - 1] = c.rhs;
    }
  }

  const multiplier = minimize ? 1.0 : -1.0;
  for (let j = 0; j < nVars; j++) {
    phase2Tableau[m][j] = objective[j] * multiplier;
  }

  for (let i = 0; i < m; i++) {
    const basisVar = basis[i];
    if (basisVar < nPhase2Vars) {
      const factor = phase2Tableau[m][basisVar];
      for (let j = 0; j < p2Cols; j++) {
        phase2Tableau[m][j] -= factor * phase2Tableau[i][j];
      }
    }
  }

  const phase2Result = runSimplex(phase2Tableau, basis, m);
  if (phase2Result === 'unbounded') {
    return { success: false, solution: [], objectiveValue: 0, status: 'unbounded' };
  }
  if (phase2Result === 'max_iterations') {
    return { success: false, solution: [], objectiveValue: 0, status: 'max_iterations' };
  }

  const solution = new Array(nVars).fill(0);
  for (let i = 0; i < m; i++) {
    const basisVar = basis[i];
    if (basisVar < nVars) {
      solution[basisVar] = phase2Tableau[i][p2Cols - 1];
    }
  }

  for (let j = 0; j < nVars; j++) {
    if (Math.abs(solution[j]) < 1e-9) {
      solution[j] = 0;
    }
  }

  let finalObjVal = -phase2Tableau[m][p2Cols - 1] * multiplier;
  if (Math.abs(finalObjVal) < 1e-9) {
    finalObjVal = 0;
  }

  return {
    success: true,
    solution,
    objectiveValue: finalObjVal,
    status: 'optimal'
  };
}

export function solveBinaryLP(objective, minimize, constraints) {
  const nVars = objective.length;
  let bestObj = minimize ? Infinity : -Infinity;
  let bestSol = [];
  let found = false;

  function branchAndBound(currentConstraints) {
    const res = solveLP(objective, minimize, currentConstraints);
    if (!res.success) {
      return;
    }

    if (minimize) {
      if (res.objectiveValue >= bestObj - 1e-7) return;
    } else {
      if (res.objectiveValue <= bestObj + 1e-7) return;
    }

    let fractionalIdx = -1;
    for (let i = 0; i < nVars; i++) {
      const val = res.solution[i];
      const dist = Math.abs(val - Math.round(val));
      if (dist > 1e-5) {
        fractionalIdx = i;
        break;
      }
    }

    if (fractionalIdx === -1) {
      bestObj = res.objectiveValue;
      bestSol = [...res.solution];
      found = true;
      return;
    }

    const extra1 = {
      lhs: new Array(nVars).fill(0),
      type: '<=',
      rhs: 0
    };
    extra1.lhs[fractionalIdx] = 1;
    branchAndBound([...currentConstraints, extra1]);

    const extra2 = {
      lhs: new Array(nVars).fill(0),
      type: '>=',
      rhs: 1
    };
    extra2.lhs[fractionalIdx] = 1;
    branchAndBound([...currentConstraints, extra2]);
  }

  const initialConstraints = [...constraints];
  for (let i = 0; i < nVars; i++) {
    const bound = {
      lhs: new Array(nVars).fill(0),
      type: '<=',
      rhs: 1
    };
    bound.lhs[i] = 1;
    initialConstraints.push(bound);
  }

  branchAndBound(initialConstraints);

  if (found) {
    return {
      success: true,
      solution: bestSol.map(x => Math.round(x)),
      objectiveValue: bestObj,
      status: 'optimal'
    };
  } else {
    return {
      success: false,
      solution: [],
      objectiveValue: 0,
      status: 'infeasible'
    };
  }
}
