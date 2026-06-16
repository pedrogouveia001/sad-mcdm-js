# sad-mcdm-js: Biblioteca de Motores de Decisão Multicritério (JS / TS)

Biblioteca unificada em **TypeScript e JavaScript (ES Modules)** contendo resolvedores matemáticos e simulação de Monte Carlo para Apoio à Decisão Multicritério (MCDM - Multi-Criteria Decision Making). 

Esta biblioteca é o equivalente exato em ecossistema JavaScript do pacote Python `sad-mcdm-lib` e do pacote R `sadMCDM`, fornecendo as mesmas saídas numéricas exatas com consistência matemática garantida.

## Características

* **Zero Dependências**: A biblioteca possui um resolvedor **Simplex (Método das Duas Fases)** e branch-and-bound binário nativo em pure JS/TS. Isso significa que ela funciona de forma 100% autônoma no navegador (client-side) e no backend (Node.js, Deno, Bun) sem exigir compilação ou instalação de pacotes externos pesados de otimização.
* **Código Híbrido**: Disponibiliza arquivos `.ts` originais com tipagem estática rigorosa e arquivos `.js` em módulos ES puros prontos para rodar.
* **Painel de Validação Visual**: Inclui uma página interativa HTML para rodar as asserções e testes numéricos no próprio navegador em tempo real.

---

## Estrutura do Projeto

* `src/simplex.ts` / `.js`: Resolvedor de Programação Linear Simplex nativo.
* `src/solvers.ts` / `.js`: Implementação dos 9 resolvedores MCDM.
* `src/monteCarlo.ts` / `.js`: Motor estocástico de simulação de Monte Carlo.
* `tests/index.html`: Dashboard visual e interativo de testes em HTML/CSS.
* `tests/testRunner.js`: Suíte contendo as 36 asserções matemáticas idênticas às versões R e Python.

---

## Documentação das Funções e Resolvedores

Todas as funções aceitam tipos padrão do JavaScript:
- `matrix_data` (`number[][]`): Matriz de consequências (linhas de alternativas, colunas de critérios).
- `criteria_types` (`string[]`): Vetor contendo `"benefit"` ou `"cost"`.
- `preference_data` (`object`): Dicionário de preferências e parâmetros de julgamento.
- `criteria_ids` (`number[]`): Vetor de identificadores dos critérios (e.g. `[1, 2]`).
- `alternatives_ids` (`number[]`): Vetor de identificadores das alternativas (e.g. `[1, 2, 3]`).

### 1. `solve_ahp`
Processo Hierárquico Analítico (AHP) com Média Geométrica de Linhas e Razão de Consistência (CR).
```javascript
import { solve_ahp } from './src/solvers.js';
const res = solve_ahp(matrix, types, preferenceData, criteriaIds, alternativeIds);
```

### 2. `solve_bwm`
Best-Worst Method (BWM) com otimização minimax via Programação Linear nativa.
```javascript
import { solve_bwm } from './src/solvers.js';
const res = solve_bwm(matrix, types, preferenceData, criteriaIds, alternativeIds);
```

### 3. `solve_bwt`
Best-Worst Tradeoff (BWT) com interpolação de bisseção de utilidades.
```javascript
import { solve_bwt } from './src/solvers.js';
const res = solve_bwt(matrix, types, preferenceData, criteriaIds, alternativeIds);
```

### 4. `solve_electre`
Família de métodos ELECTRE (suporta ELECTRE I, II e TRI para ordenação de categorias).
```javascript
import { solve_electre } from './src/solvers.js';
const res = solve_electre(matrix, types, preferenceData, criteriaIds, alternativeIds);
```

### 5. `solve_macbeth`
Método MACBETH com calibração de escala de atratividade qualitativa semântica baseada em PL.
```javascript
import { solve_macbeth } from './src/solvers.js';
const res = solve_macbeth(matrix, types, preferenceData, criteriaIds, alternativeIds);
```

### 6. `solve_promethee`
Métodos PROMETHEE I (parcial), PROMETHEE II (completo) e PROMETHEE V (otimização de portfólio restrita por orçamento através de branch-and-bound binário).
```javascript
import { solve_promethee } from './src/solvers.js';
const res = solve_promethee(matrix, types, preferenceData, criteriaIds, alternativeIds);
```

### 7. `solve_smarts_smarter`
Métodos SMARTS (pesos swing informados) e SMARTER (pesos centróides ROC derivados de ordenação ordinal).
```javascript
import { solve_smarts_smarter } from './src/solvers.js';
const res = solve_smarts_smarter(matrix, types, preferenceData, criteriaIds, "smarter");
```

### 8. `solve_topsis`
Método TOPSIS baseado na proximidade geométrica das alternativas em relação às soluções ideais positiva e negativa.
```javascript
import { solve_topsis } from './src/solvers.js';
const res = solve_topsis(matrix, types, preferenceData, criteriaIds, alternativeIds);
```

### 9. `solve_vikor`
Método VIKOR integrando a utilidade de grupo máxima e o arrependimento individual.
```javascript
import { solve_vikor } from './src/solvers.js';
const res = solve_vikor(matrix, types, preferenceData, criteriaIds, alternativeIds);
```

### 10. `run_monte_carlo`
Simulação estocástica que perturba a matriz de consequências para verificar estabilidade do ranking.
```javascript
import { run_monte_carlo } from './src/monteCarlo.js';
const mc = run_monte_carlo(matrix, types, weights, variationsPct, numSimulations, "topsis", preferenceData, criteriaIds);
```

---

## Exemplo Rápido de Uso (TOPSIS e Monte Carlo)

```javascript
import { solve_topsis } from './src/solvers.js';
import { run_monte_carlo } from './src/monteCarlo.js';

// 3 alternativas, 2 critérios
const matrix = [
  [10.0, 100.0],
  [20.0, 50.0],
  [30.0, 0.0]
];
const types = ["benefit", "cost"];
const pref = {
  weights: { "1": 50.0, "2": 50.0 }
};

const criteria = [1, 2];
const alternatives = [1, 2, 3];

// Executando o TOPSIS
const resultado = solve_topsis(matrix, types, pref, criteria, alternatives);
console.log("Pontuações de Proximidade:", resultado.global_scores);
console.log("Rankings Finais:", resultado.ranks); 
// Alternativa 3 fica em 1º (rank = 1), Alternativa 1 fica em 3º (rank = 3)

// Rodando Simulação de Monte Carlo com variação de 10%
const mc = run_monte_carlo(matrix, types, [0.5, 0.5], [10, 10], 1000, "topsis", pref, criteria);
console.log("Probabilidade de ficar em 1º Lugar:", mc.first_place_probabilities);
```

---

## Como Validar Localmente
Basta abrir o arquivo [tests/index.html](tests/index.html) diretamente no seu navegador. O painel executará a suíte de testes automaticamente e exibirá um dashboard com os resultados das asserções.
