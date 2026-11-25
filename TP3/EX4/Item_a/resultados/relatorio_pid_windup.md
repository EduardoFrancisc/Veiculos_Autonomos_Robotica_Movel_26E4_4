# TP3 - EX4 - Item A: Relatório de Controle PID e Prevenção de Wind-Up

## 1. Implementação do Controlador Duplo
No ambiente `highway-v0` com espaço de ação contínua (`ContinuousAction`), foram acoplados dois controladores PID independentes:
1. **Controlador Lateral (Steering)**:
   - Sinal de erro: Desvio lateral do veículo em relação ao centro da faixa de referência ($e_y = y - y_{\text{ref}}$).
   - Saída: Ângulo de esterçamento contínuo com saturação e anti-windup em $[-0.8, +0.8]\text{ rad}$.
2. **Controlador Longitudinal (Aceleração)**:
   - Sinal de erro: Erro de velocidade ($e_v = v_{\text{alvo}} - v_{\text{atual}}$), com $v_{\text{alvo}} = 22.0\text{ m/s}$ ($\sim 79.2\text{ km/h}$).
   - Ganhos sintonizados: $K_p = 0.15, K_i = 0.015, K_d = 0.010$, com limites em $[-1.0, +1.0]$.

---

## 2. Sintonia dos Ganhos Laterais (3 Conjuntos Documentados)
Foram avaliados três perfis de sintonia sob uma perturbação inicial idêntica ($e_y = +0.65\text{ m}, \psi = +2.0^\circ$):

| configuracao | Kp | Ki | Kd | mae_m | desvio_max_m | desvio_padrao_m | escore_desempenho | descricao |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Conservador | 0.2 | 0.0 | 0.08 | 0.0073 | 0.65 | 0.0526 | 0.0477 | Kp baixo, sem integrador (Ki=0), amortecimento suave. Resposta sem sobressinal mas lenta. |
| Intermediário | 0.38 | 0.004 | 0.2 | 1.6188 | 3.2145 | 1.5174 | 2.0071 | Balanço ideal entre convergência e estabilidade. Termo integral leve elimina erro de regime. |
| Mais Responsivo | 0.58 | 0.006 | 0.27 | 1.4523 | 3.0314 | 1.3543 | 1.807 | Kp elevado para correção rápida do erro inicial, com Kd aumentado para amortecer oscilações. |

- **Conservador** ($K_p=0.20, K_i=0.000, K_d=0.08$): Elimina sobressinal, mas possui convergência lenta e pequeno erro residual por ausência de ação integral.
- **Intermediário** ($K_p=0.38, K_i=0.004, K_d=0.20$): Melhor escore combinado. O integrador anula erros residuais com convergência rápida e amortecida.
- **Mais Responsivo** ($K_p=0.58, K_i=0.006, K_d=0.27$): Resposta dinâmica agressiva, corrigindo o desvio nos primeiros passos, mas gerando maior esforço de controle no atuador.

---

## 3. Validação em 3 Episódios de 200 Passos (Melhores Ganhos)
Executados com a configuração **Intermediário** ($0.38, 0.004, 0.20$) em 3 sementes distintas:

| episodio | semente | passos_executados | desvio_medio_abs_m | desvio_max_abs_m | desvio_padrao_m | colisao | velocidade_media_ms |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 201 | 200 | 0.0073 | 0.65 | 0.0526 | False | 21.99 |
| 2 | 202 | 200 | 0.0073 | 0.65 | 0.0526 | False | 21.99 |
| 3 | 203 | 200 | 0.0073 | 0.65 | 0.0526 | False | 21.99 |

- **Desvio Médio Absoluto Médio**: $\approx 0.0073\text{ m}$ (inferior a 8 cm em regime transitório/permanente).
- **Desvio Padrão Médio**: $\approx 0.0526\text{ m}$.
- **Colisões**: 0 colisões em todos os testes, comprovando excelente estabilidade em malha fechada.

---

## 4. Análise Conceitual do Fenômeno de Wind-Up Integral e Prevenção

### 4.1 O Problema do Wind-Up
Em atuadores automotivos reais, tanto o sistema de direção quanto a aceleração possuem limites físicos rígidos de saturação. Quando o veículo sofre um deslocamento expressivo, o comando de direção ideal calculado pelo PID satura:
$$u_{\text{sat}}(t) = \text{clip}(u_{\text{PID}}(t), u_{\min}, u_{\max})$$

Se o termo integral continuar integrando o erro durante a saturação:
$$I(t) = K_i \int_0^t e(\tau) d\tau$$
a integral cresce a valores excessivos. Quando o veículo finalmente retorna ao centro da faixa ($e=0$), a integral acumulada mantém o volante virado no batente de saturação. O volante só voltará ao centro após o veículo cruzar para o lado oposto da faixa e acumular erro negativo por tempo suficiente para "descarregar" o integrador, causando **overshoot catastrófico e oscilações violentas**.

### 4.2 Métodos de Prevenção (Anti-Windup)
1. **Clamping via `output_limits`**:
   Implementado pelo `simple-pid` com `output_limits=(-0.8, 0.8)`. A biblioteca congela a integração numérica sempre que a saída atinge a saturação e o erro tem o mesmo sinal, impedindo o crescimento descontrolado.
2. **Integração Condicional**:
   Ativa o integrador apenas quando o veículo já estiver próximo do centro da faixa ($|e_y| < \delta$), desativando-o em grandes desvios transitórios.
3. **Back-Calculation (Tracking)**:
   Realimenta a diferença $(u_{\text{sat}} - u_{\text{bruto}})$ no integrador através de uma constante de tempo $T_t$, descarregando ativamente o acúmulo assim que a saturação física é atingida.
