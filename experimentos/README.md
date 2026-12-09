# Guia de Execução — Comparação de Metaheurísticas (Projeto-HM / SBPO)

O ponto de entrada principal do projeto é o **`main.py`** na raiz do repositório, que integra os módulos em `experimentos/` (`ag_crossovers.py` e `experimentos.py`) para comparar **Simulated Annealing (SA)**, **Busca Tabu (TS)** e **Algoritmo Genético (GA)** com crossovers **OX**, **PMX** e **POX** sob orçamento fixo de avaliações.

---

## Pré-requisitos

- **Python 3.10+** (testado em Python 3.12)
- Biblioteca **`scipy`** (utilizada no teste pareado de Wilcoxon):
  ```powershell
  pip install scipy
  ```

---

## 1. Comandos Principais (a partir da raiz do projeto)

### Validar os operadores de crossover (OX, PMX, POX)
Executa 20.000 cruzamentos aleatórios por operador e verifica a equivalência exata do `GA-OX` novo com o `algoritmo_genetico` original nas seeds `0` a `4`:
```powershell
python main.py --testar-crossovers
```

### Cenário de validação da Tabela 3 do artigo (3 tarefas, 2 equipes, ótimo = 58.00)
```powershell
python main.py --tabela3
```

### Teste rápido do pipeline (`--rapido`)
Roda um grid reduzido com poucas seeds (`0–2` no grid e `1000–1004` na validação) em cerca de **1 minuto**, salvando em `experimentos/resultados_rapido/`:
```powershell
python main.py --rapido
```

### Experimento completo (3.040 execuções)

- **Rodar tudo de uma vez (~18–20 minutos):**
  ```powershell
  python main.py
  ```

- **Rodar em blocos retomáveis (`--limite-tempo`):**
  O progresso é salvo linha a linha em `experimentos/resultados/resultados.csv`, pulando automaticamente execuções já concluídas. Para rodar em blocos (ex.: 240 segundos / 4 minutos):
  ```powershell
  python main.py --limite-tempo 240
  ```
  Repita o mesmo comando até a saída exibir `STATUS: COMPLETO (...)`.

---

## 2. Todas as Opções de CLI (`python main.py --help`)

| Parâmetro | Padrão | Descrição |
| :--- | :--- | :--- |
| `--orcamento` | `18000` | Orçamento fixo $B$ de avaliações da função objetivo por execução. |
| `--seeds-grid` | `0-9` (`0-2` em `--rapido`) | Faixa ou lista de seeds do grid (ex.: `"0-9"` ou `"0,1,2,3"`). |
| `--seeds-validacao` | `1000-1029` (`1000-1004` em `--rapido`) | Seeds reservadas para validação (aborta se houver interseção com `--seeds-grid`). |
| `--instancias` | `principal,especializada` | Instâncias a executar (`principal`, `especializada` ou ambas separadas por vírgula). |
| `--fase` | `tudo` | Etapa a executar: `grid`, `validacao`, `relatorio` ou `tudo`. |
| `--limite-tempo` | *(sem limite)* | Tempo máximo (em segundos) da invocação atual antes de pausar com segurança. |
| `--rapido` | *(desativado)* | Ativa o modo de teste de fumaça (grid reduzido e poucas seeds). |
| `--sep` | `,` | Separador dos CSVs (`,` padrão; use `";"` para Excel pt-BR). |
| `--outdir` | `experimentos/resultados` | Diretório de saída (`experimentos/resultados_rapido` quando `--rapido` está ativo). |
| `--tabela3` | *(desativado)* | Executa o cenário da Tabela 3 (3 tarefas, 2 equipes, ótimo = 58.00). |
| `--testar-crossovers` | *(desativado)* | Executa apenas os testes unitários dos crossovers OX, PMX e POX. |

### Exemplos adicionais

- **Rodar apenas uma instância:**
  ```powershell
  python main.py --instancias principal
  ```

- **Rodar as fases separadamente:**
  ```powershell
  python main.py --fase grid
  python main.py --fase validacao
  python main.py --fase relatorio
  ```

- **Regerar tabelas resumo com `;` para Excel pt-BR (após concluir `resultados.csv`):**
  ```powershell
  python main.py --fase relatorio --sep ";"
  ```

---

## 3. Arquivos Gerados em `experimentos/resultados/`

- `instancias/instancia_42t_6e_seed42.txt` e `instancias/instancia_60t_8e_seed100.txt`: bases sintéticas (`principal` e `especializada`).
- `resultados.csv`: registro bruto retomável (1 linha por execução).
- `resumo_grid.csv` e `melhores_do_grid.csv`: desempenho completo no grid, configurações vencedoras por rótulo e marcação de parâmetros na borda.
- `resumo_validacao.csv`: estatísticas nas 30 seeds reservadas (`melhor_grid` e `padrao`).
- `testes_pareados.csv`: testes pareados de Wilcoxon por seed com correção de Holm-Bonferroni.
- `melhor_seed_por_algoritmo.csv`: conferência do recálculo da melhor seed de validação de cada rótulo.
- `documento_principal.txt` e `documento_especializada.txt`: cópia do `.txt` da instância acrescida da alocação detalhada por equipe da melhor seed de cada rótulo.
- `auditoria_seeds.md`: verificação automática (✅/❌) dos 7 critérios de integridade experimental.
