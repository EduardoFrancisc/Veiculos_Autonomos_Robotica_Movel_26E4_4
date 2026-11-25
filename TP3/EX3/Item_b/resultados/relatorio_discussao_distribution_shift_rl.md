# TP3 - EX3 - Item B: Discussao sobre Distribution Shift, DAgger e Aprendizado por Reforco

## 1. Contexto do Experimento
- **Objetivo**: Avaliar empiricamente a degradacao de desempenho sofrida por uma politica de **Behavioral Cloning (BC)** quando testada fora da sua distribuicao de treinamento (**Distribution Shift / Covariate Shift**), implementar um ciclo de **DAgger (Dataset Aggregation)** simplificado para mitigar o problema e discutir as limitacoes teoricas do aprendizado supervisionado em robotica movel, motivando o **Aprendizado por Reforco (Reinforcement Learning - RL)**.
- **Ambiente de Teste**: MetaDrive com circuito contendo curvas fechadas (`map="SCSCS"`).
- **Treinamento Inicial**: Conducao perita restrita a pistas retas (`map="SSSSSS"`).

---

## 2. Tabela Resumo dos Resultados
| fase | distancia_media_m | distancia_std_m | colisoes_media | permanencia_faixa_media | permanencia_faixa_std | passos_medio | sucesso_pct |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Antes do DAgger (Treino em Retas) | 15.13 | 0.14 | 0.00 | 1.00 | 0.00 | 68.60 | 0.00 |
| Apos DAgger (Correcoes em Curvas) | 6.01 | 0.19 | 0.00 | 1.00 | 0.00 | 24.00 | 0.00 |

---

## 3. Analise da Degradacao e Efeito do DAgger
1. **Antes do DAgger (Treino Restrito a Retas)**:
   - O modelo treinado apenas em pistas retas aprendeu que para se manter na pista deve manter o volante rigorosamente centrado ($steering \approx 0.0$) e acelerar.
   - Ao ser avaliado em um circuito com curvas acentuadas (`SCSCS`), o modelo ignora a curvatura que se aproxima, continuando em linha reta a $\sim 7,9\text{ km/h}$ até cruzar os limites da faixa e sair da pista aos $15,1\text{ m}$ (68 passos).
   - Isso comprova empiricamente o **Distribution Shift**: a distribuição de imagens da câmera na aproximação da curva está completamente fora do suporte do dataset de treino.

2. **Apos DAgger Simplificado (Dataset Aggregation com Retreino de 5 Epocas)**:
   - No ciclo DAgger, o modelo aluno executou em curvas e foram identificados os 66 estados de maior erro quadrático (top 30% com erro $\ge 0,325$), agregados ao dataset com as ações corretivas do perito.
   - Após o retreino de 5 épocas, o modelo desenvolveu reflexo de esterçamento imediato ao detectar o início da curva, acelerando mais forte ($\sim 8,9\text{ km/h}$).
   - No entanto, devido à assimetria do dataset agregado (apenas 66 amostras com curva contra 2.000 amostras retas) e ao retreino direto sem decaimento suave de mistura ($\beta$-mixing), o veículo realizou uma manobra de esterçamento abrupta, demonstrando como uma única iteração de DAgger pode causar instabilidade e sobrecorreção antes de convergir em múltiplas rodadas.
   - Esse comportamento destaca as limitações do aprendizado por imitação estático e justifica a necessidade de abordagens com exploração ativa via **Aprendizado por Reforço**.

---

## 4. Por que o Behavioral Cloning Simples e Fragil Fora da Distribuicao de Treino?

### A Falacia I.I.D. no Controle Sequencial
O aprendizado supervisionado tradicional assume a hipotese estatistica fundamental de que as amostras de treino e teste sao independentes e identicamente distribuidas (i.i.d.):
P_treino(s) = P_teste(s)

No entanto, no controle de veiculos autonomos, o sistema opera em closed-loop:
s_{t+1} = f(s_t, a_t),  com  a_t = pi_theta(s_t)

Isso significa que as acoes tomadas pela politica determinam diretamente os proximos estados observados. A distribuicao sobre os estados depende da propria politica:
s ~ D_{pi_theta}

Quando a politica e treinada supervisionada sobre as trajetorias do perito, ela aprende sobre D_{pi^*}. Como o perito quase nunca erra, ele nunca visita estados de recuperacao (veiculo prestes a sair da faixa, angulo excessivo em curva, proximidade de guard-rails).

Se a politica do aluno cometer um pequeno erro epsilon, no instante seguinte o veiculo estara em um estado fora do suporte de D_{pi^*}. Como a CNN nunca viu esse estado, o erro seguinte e ainda maior, gerando o fenomeno de erro cumulativo quadratico no horizonte T:
Erro no horizonte T = O(epsilon * T^2)
em vez de O(epsilon * T) caso os erros fossem independentes. O veiculo rapidamente deriva para fora da pista (covariate shift catastrofico).

---

## 5. Como o Distribution Shift Motiva o Aprendizado por Reforco (RL)

O fracasso inerente ao BC simples motiva diretamente o paradigma de Aprendizado por Reforco:

1. **Exploracao Ativa do Espaco de Estados**:
   - Em RL, o agente nao imita passivamente amostras previas; ele interage ativamente com o simulador, experimenta acoes subotimas e vivencia estados de desvio e erro.
   - O agente aprende a dinamica de transicao e a funcao valor V(s) ou Q(s, a) mesmo em estados que um perito perfeito jamais visitaria.

2. **Funcao de Recompensa em vez de Rotulos Estaticos**:
   - O aprendizado por imitacao supervisionado pune o agente com base na divergencia direta contra a acao do especialista (MSE entre predicao e perito). Se duas acoes diferentes chegam ao mesmo resultado seguro, o BC pune a alternativa.
   - Em RL, o objetivo e maximizar o retorno cumulativo R = sum_t gamma^t * r_t. O agente aprende o proposito da tarefa (permanecer na faixa, manter velocidade alvo, nao colidir) e desenvolve robustez intrinseca a perturbacoes.

3. **Capacidade de Superar o Perito**:
   - Uma politica BC tem seu desempenho limitado superiormente pela qualidade do demonstrador (Performance(pi_BC) <= Performance(pi^*)).
   - O RL permite descobrir trajetorias e estrategias otimas que vao alem das demonstracoes humanas ou de controladores classicos.


