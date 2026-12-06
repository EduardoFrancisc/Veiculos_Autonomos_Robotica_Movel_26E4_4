# Discussao: quando preferir BC, RL ou BC->RL?

## Behavioral Cloning (BC)
Preferivel quando ha um especialista confiavel e demonstrável (humano/perito),
quando explorar online e perigoso/caro, ou como warm start rapido e barato.
Limites: sofre de covariate shift (erros acumulam fora da distribuicao),
imita inclusive vieses do especialista e nao otimiza a recompensa de seguranca
diretamente. No TP3 Q3, o BC de regressao no MetaDrive ilustra esse papel.

## RL (PPO/DQN)
Preferivel quando existe simulador fiel e barato, recompensa bem especificada
e necessidade de superar o especialista explorando contraexemplos. Limites:
custo de interacao, instabilidade/sensibilidade a hiperparametros e risco de
otimizar a recompensa errada (reward hacking) sem restricoes de seguranca.

## Hibrido BC->PPO (fine-tuning, este item)
Combina o arranque guiado do BC (bom ponto inicial, menos exploracao aleatoria)
com o refinamento por recompensa do RL. E a escolha pratica em sistemas
autonomos reais: pre-treina com dados humanos/frota, refina em simulador/
track fechado com restricoes, e valida com metricas de seguranca antes de
qualquer iteracao em via publica. A melhora aqui e empirica: deve ser
demonstrada pelas metricas, nao pressuposta.
