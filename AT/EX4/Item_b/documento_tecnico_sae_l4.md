# Documento Técnico — Arquitetura de Veículo Autônomo Urbano SAE L4 para Campus Universitário

**Escopo e ODD (Operational Design Domain).** Propõe-se um shuttle elétrico de baixa velocidade operando em nível SAE L4 dentro de um domínio restrito e mapeado: vias internas de campus universitário, velocidade máxima de 30 km/h (10 km/h em zonas escolares e de pedestres), rotas georreferenciadas com mapa prévio de alta definição, operação diurna e crepuscular, chuva leve tolerada com degradação graciosa, sem condução em rodovias. Fora do ODD, o veículo executa uma manobra de risco mínimo (MRM): redução de velocidade e parada segura no bordo da via. Não há condutor a bordo em operação plena; a assistência remota atua apenas como apoio de exceção, nunca como canal contínuo de condução. Essa restrição de domínio é a premissa central de segurança: diferentemente do L2 dos exercícios anteriores, em que o condutor monitora continuamente o ambiente, e do L3, em que o sistema executa a tarefa de direção dinâmica (DDT) dentro do ODD com o humano como fallback, no L4 proposto **o sistema assume integralmente a DDT dentro do ODD**, incluindo detecção de saída do domínio e paralisação segura sem intervenção humana.

## 1. Especificação de sensores

A suíte é redundante por função, não por quantidade: cada modalidade cobre a fraqueza física das demais. Câmeras são baratas e ricas semanticamente, mas degradam com contraluz, chuva e sujeira. LiDAR fornece geometria métrica precisa e independente de iluminação, porém atenua em chuva intensa e tem custo elevado. Radar penetra melhor em precipitação e mede velocidade radial por efeito Doppler, com resolução angular pobre. IMU entrega odometria de alta taxa em curtos períodos, mas deriva. GPS/RTK ancora o mapa global, mas falha em cânions urbanos. A tabela resume quantidade, posicionamento, modelo de referência de baixo custo e justificativa.

| Sensor | Qtd. | Posicionamento | Modelo de referência (custo unitário estimado) | Justificativa |
|---|---:|---|---|---|
| Câmera RGB frontal | 1 | Para-brisa, eixo óptico longitudinal, altura ~1,4 m | Câmera industrial global-shutter 2 MP (ex.: Basler acA2000 / equivalente) — R$ 3 mil–6 mil | Detecção de faixas, pedestres e placas; base dos módulos TP1/YOLO validados |
| Câmeras laterais/traseiras | 3 | Retrovisores laterais e traseira | Mesma família, lentes ~100° — R$ 3 mil–6 mil cada | Cobertura 360° para mudança de faixa e ré em paradas |
| Câmera estéreo frontal (par) | 1 par | Barra sobre o para-brisa, base ~30 cm | Par global-shutter sincronizado — R$ 6 mil–12 mil | Profundidade por disparidade como redundância de curta distância |
| LiDAR 360° mecânico | 1 | Teto, centro, campo vertical −15° a +15° | Velodyne VLP-16 (16 canais, 360°) — R$ 45 mil–70 mil |default de localização métrica, ICP/EKF-SLAM e detecção de obstáculos 3D |
| LiDAR sólido de curto alcance | 2 | Cantos dianteiros, focados em travessias | Livox Mid-360 / equivalente — R$ 12 mil–20 mil cada | Faixa de pedestres e cruzamentos onde o 360° de teto tem sombra |
| Radar 77 GHz | 4 | Frontal (1 longo alcance) e cantos (3 curto alcance) | Continental ARS 408 / Aptiv equivalente — R$ 4 mil–9 mil cada | Velocidade radial e obstáculos em chuva/neblina; âncora do TTC |
| IMU | 1 (+1 redundante) | Centro de massa, rígida ao chassi | Xsens MTi-300 / MEMS tático — R$ 8 mil–25 mil | Odometria 200 Hz, ponte em falhas de GPS/câmera entre scans |
| GPS/GNSS RTK | 1 antena dupla | Teto, afastada de estruturas metálicas | u-blox ZED-F2P + estação base RTK — R$ 5 mil–12 mil | Posição global centimétrica com mapa prévio; heading por antena dupla |
| Odometria de rodas (encoders) | 4 | Cubos das rodas | Encoders integrados ao trem de força — R$ 1 mil–3 mil | Restrição não-holonômica e fusão com IMU |
| Ultrassom (curto alcance) | 8 | Para-choques dianteiro/traseiro | Sensores de estacionamento automotivos — R$ 300–800 cada | Manobra de parada e aproximação final a paradas, < 3 m |

**Modelo de custo.** O custo de sensores situa-se entre R$ 140 mil e R$ 230 mil por veículo, dominado pelo LiDAR de teto. A estratégia de custo é deliberadamente assimétrica: um único LiDAR mecânico de referência para localização/mapa (função crítica do L4) e sensores baratos em redundância nos pontos cegos. Câmeras e radares de série automotiva mantêm o custo marginal baixo a cada unidade adicional da frota, enquanto o LiDAR é compartilhado conceitualmente com o mapa prévio: uma vez mapeado o campus, veículos subsequentes podem operar com LiDAR de menor custo apenas para relocalização, hipótese a validar na Fase 3 do roadmap. Todos os sensores são sincronizados por hardware (trigger/PTP) com carimbo de tempo comum, requisito sem o qual fusão e calibração extrínseca são inviáveis.

## 2. Diagrama de blocos da arquitetura de software

A arquitetura é modular percepção → localização → planejamento → controle, com um supervisor de segurança transversal que pode vetar comandos, forçar degradação ou disparar a MRM. A separação segue a deontologia validada nos exercícios: percepção clássica e aprendida da TP1/TP2, localização por ICP/EKF-SLAM do AT EX2, planejamento por spline do TP3 e controle PID do TP3/AT EX1, agora orquestrados em tempo real.

```mermaid
flowchart LR
    subgraph SENS["Sensores (Seção 1)"]
        CAM["Câmeras RGB/estéreo"]
        LID["LiDAR 360° + laterais"]
        RAD["Radar 77 GHz"]
        IMU["IMU + encoders"]
        RTK["GNSS RTK"]
    end
    subgraph PERC["Percepção"]
        LANE["Detector de faixas<br/>BEV+HLS/Sobel+Canny/Hough+polyfit"]
        YOLO["YOLOv8n<br/>veículos/pedestres"]
        FLOW["Fluxo óptico LK<br/>velocidade (verificação)"]
        FUSE["Fusão e tracking<br/>objetos + incerteza"]
    end
    subgraph LOC["Localização"]
        ICP["ICP ponto-a-ponto (SVD)"]
        EKF["EKF-SLAM range/bearing"]
        MAP["Mapa prévio HD do campus"]
        POSE["Pose estimada + covariância"]
    end
    subgraph PLAN["Planejamento"]
        GLOB["Global: grafo viário + A*"]
        LOCP["Local: spline cúbica / FSM<br/>SEGUIR_FAIXA, ULTRAPASSAR, FREAR"]
        PRED["Predição de agentes<br/>velocidade + TTC"]
    end
    subgraph CTRL["Controle"]
        PIDL["PID lateral (steering)"]
        PIDS["PID longitudinal (aceleração/freio)"]
        SAFE["Supervisor de segurança<br/>watchdog, MRM, degradação"]
    end
    CAM --> LANE
    CAM --> YOLO
    CAM --> FLOW
    LID --> ICP
    LID --> EKF
    RAD --> FUSE
    YOLO --> FUSE
    LANE --> FUSE
    ICP --> POSE
    EKF --> POSE
    MAP --> POSE
    RTK --> POSE
    IMU --> POSE
    FUSE --> PRED
    POSE --> GLOB
    GLOB --> LOCP
    PRED --> LOCP
    LOCP --> PIDL
    LOCP --> PIDS
    POSE --> PIDL
    POSE --> PIDS
    SAFE -.->|veta/força parada| PIDL
    SAFE -.->|veta/força parada| PIDS
    FUSE -.-> SAFE
    POSE -.-> SAFE
```

Cada bloco publica mensagens tipadas com carimbo de tempo e covariância associada; o supervisor consome latência e saúde de cada módulo. Falha de percepção além de limiar temporal degrada a velocidade máxima permitida e, persistindo, aciona a MRM — comportamento já prototipado na FSM do AT EX1 (perogates de 500 steps com Gantt de estados) e no agente integrado do AT EX4 Item A.

## 3. Técnicas escolhidas por módulo (referências DR2/DR4)

A tabela abaixo referencia implementações efetivamente construídas e medidas nos exercícios (TP1–TP3 e AT/EX), com valores reais obtidos em simulação. "Escolha" justifica a técnica contra ao menos uma alternativa.

| Módulo | Técnica escolhida | Referência executada | Resultado medido | Justificativa vs. alternativa |
|---|---|---|---|---|
| Percepção de faixas | BEV + HLS/Sobel + Canny/Hough + polyfit quadrático | TP1 EX3 / AT EX4 Item A | Agente integrado: faixa válida em 100% de 2500 steps, 100% dentro da faixa (proxy); detector isolado TP2 EX4: 91/200 detecções válidas sem recalibração por câmera | Interpretação direta e custo nulo de inferência; U-Net de segmentação seria mais robusta sob chuva, mas exige dataset rotulado do campus e GPU — mantida como evolução, não como base certificável inicial |
| Percepção de objetos | YOLOv8n (COCO filtrado a tráfego) | TP2 EX4 Item B / AT EX1 Item B / AT EX4 Item A | 9,46 → 6,93 FPS na CPU (−26,7%) ao ativar YOLO 640; 19,7 FPS de pipeline no agente integrado (imgsz 416); 532 objetos em 500 steps | Nano sacrifica precisão por latência previsível; Faster R-CNN é mais preciso, porém inviável em CPU embarcada a 10 Hz |
| Velocidade por visão | Fluxo óptico Lucas-Kanade + calibração linear px/s→m/s | TP2 EX3 Item_b / AT EX1 Item B | MAE de velocidade 1,34–4,28 m/s por episódio, R² final 0,17–0,45 | Útil apenas como verificação cruzada barata; RAFT profundo seria mais preciso, mas seu custo contradiz o orçamento de latência — radar/IMU permanecem primários |
| Localização (scan matching) | ICP ponto-a-ponto 2D com SVD (numpy) | AT EX2 Item A | Registro de 2 scans: RMSE 0,0919 m, fitness 1,0, rotação estimada 1,50° vs. GT 1,70°; drift odometria 0,2849 m em 50 scans | Transparência e ausência de dependência pesada; NDT/Open3D é alternativa madura, porém caixa-preta e mais lenta por scan em CPU |
| Localização/SLAM | EKF-SLAM 2D range/bearing com landmarks circulares | AT EX2 Item_b | Erro final de pose 0,083 m vs. 0,2849 m da odometria pura (−71%); 8 landmarks estimados | EKF é suficiente para mapa de campus pequeno e landmarks esparsos; Graph-SLAM/FastSLAM escalam melhor (Seção 5), mas complicam a validação inicial |
| Planejamento local | Spline cúbica (`CubicSpline`) posição→centro da faixa-alvo + seguidor PID lateral/heading | TP3 EX4 Item_b | Manobra de 24 s, desvio máximo 9,24 m da referência, 0 colisões/infrações, mas sem concluir no horizonte de 120 steps | Curva suave com tangentes controláveis e custo O(1); lattice A* seria mais completo em tráfego, porém exige predição que o protótipo não tinha (Seção 5) |
| Controle | PID lateral + longitudinal (simple-pid, output_limits anti-windup) | TP3 EX4 Item_a / AT EX1 Item_a | Melhor sintonia conservadora (Kp 0,20; Ki 0; Kd 0,08): MAE lateral 0,0073 m, σ 0,0526 m em 3×200 steps; sintonia responsiva degradou para MAE 1,45 m | PID é auditável, sintonizável e estável na faixa de operação; MPC daria melhor seguimento dinâmico, mas exige modelo veicular identificado e solver em tempo real |
| Política aprendida (alternativa avaliada) | CNN de regressão tipo NVIDIA (steering) e RL PPO/BC | TP3 EX1 Item_b; AT EX3 Item_a | CNN: MAE 0,2142 (unidade normalizada) em teste; PPO 100k: recompensa 28,5, 0% colisões em 20 episódios, convergência em ~5k steps vs. ~45k do DQN | PPO/BC servirão para otimização fora do loop crítico de certificação; controle L4 permanece modular e verificável, não ponta-a-ponta |

Duas leituras transversais emergem dos dados. Primeiro, módulos clássicos bem calibrados atingem o orçamento de latência do campus sem GPU dedicada (pipeline integrado a 19,7 FPS). Segundo, toda técnica aprendida só entra onde há métrica externa de segurança (colisão, desvio) que a valide; o BC empatou com o PPO em recompensa na mesma seed (27,76) com treino de 0,47 s contra 40 431 s do RL, mas essa equivalência em simulador não autoriza dispensar a camada de segurança.

## 4. Requisitos de hardware embarcado

O computador de bordo deve sustentar o pipeline completo (percepção a 10 Hz, localização a 10 Hz, planejamento a 10 Hz, controle a 50–100 Hz) com folga para degradação. Adota-se plataforma NVIDIA Jetson AGX Orin (64 GB, GPU Ampere com TensorRT, CPU Arm de 12 núcleos), alimentada diretamente do barramento de tração via conversor DC-DC, com fonte redundante para a MRM. Alternativa x86 + GPU discreta foi rejeitada: maior consumo, vibração/cooling mais exigentes e pior eficiência por inferência em regime contínuo; em compensação, a plataforma Arm exige disciplina de portabilidade das dependências (ROS 2/DDS nativo facilita).

Orçamento de latência fim-a-fim (p95): percepção ≤ 120 ms (YOLO ≤ 35 ms com TensorRT/FP16 e imgsz 416–640; faixas ≤ 15 ms), fusão/tracking ≤ 30 ms, localização (ICP+EKF) ≤ 50 ms, planejamento ≤ 40 ms, controle ≤ 10 ms, total ≤ 300 ms em regime nominal — compatível com 10 Hz de decisão a 30 km/h (8,3 m/s ⇒ ~2,5 m percorridos por ciclo). O caminho de frenagem de emergência (radar + supervisor) tem orçamento próprio ≤ 100 ms e roda em núcleo isolado com watchdog independente da GPU. O orçamento elétrico total (computação + sensores + rede) é de 150–250 W, i.e., < 2% da energia de tração de um shuttle elétrico típico, gerenciável termicamente com dissipação passiva assistida e derating automático acima de 85 °C (redução de resolução do YOLO e de frequência de planejamento antes de qualquer perda funcional). Memória e armazenamento dimensionam o mapa HD do campus (dezenas de MB por rota) com margem de 10×, e a telemetria é limitada por amostragem para não competir com o barramento de tempo real.

## 5. Cenários críticos de falha e degradação graciosa

**Falha 1 — Degradação severa de percepção por chuva/neblina ou lente obstruída.** Câmeras perdem contraste e o LiDAR atenua; o detector de faixas clássico, já sensível à calibração por câmera, pode ficar inválido. Mitigação em camadas: radar e IMU sustentam velocidade e trajetória por até 2 s; o supervisor reduz o teto de velocidade para 10 km/h e amplia distâncias; persistindo a invalidez, executa MRM parando no bordo. A lição do split de cenários da TP3 (sombra, brilho) é incorporada como aumento de dados e testes de regressão por condição climática.

**Falha 2 — Perda de localização (multipath GNSS, aliasing visual em corredores repetitivos).** Sem pose confiável, qualquer planejamento é inválido. O EKF-SLAM com mapa prévio e ICP mantém relocalização por landmarks, mas a covariância cresce e o sistema deve tratar divergência como falha, não como ruído: ao ultrapassar o limiar de incerteza, degrada para velocidade de passeio e para em ponto seguro mapeado, solicitando assistência remota. Limitação conhecida: o EKF tem custo quadrático no número de landmarks e sofre com associação incorreta; por isso o mapa do campus é esparso por projeto (landmarks únicos) e o Graph-SLAM por pose-graph entra como evolução para loop closure em rotas longas, otimizando o grafo esparsamente em vez de manter um vetor de estado denso.

**Falha 3 — Pedestre/zona escolar com detecção tardia ou falsa (TTC crítico).** Um pedestre a 15 m a 30 km/h deixa menos de 2 s de reação; qualquer latência de percepção consome a margem. Mitigação: caminho de segurança independente do YOLO principal (radar frontal + regra de TTC/distância de frenagem da FSM, como no AT EX1), frenagem máxima autônoma, e zonas de velocidade reduzida georreferenciadas onde a detecção é auxiliada por mapa (travessias conhecidas). Falsos positivos frequentes são tratados por confirmação temporal no tracking, nunca por "confiança" instantânea isolada: o custo assimétrico favorece frear em falso a não frear em verdadeiro.

Em todos os casos, a degradação é **monotônica e auditável**: nunca se acelera para compensar incerteza; reduz-se velocidade, aumenta-se distância, recorre-se a modalidades íntegras e, no limite, para-se. Cada transição é registrada com carimbo, estado e motivo — requisito herdado do Gantt de FSM validado no AT EX1.

## 6. Roadmap de desenvolvimento em 4 fases

**Fase 1 — Simulação integrada (meses 0–6).** Reunir no MetaDrive/highway-env os módulos das Seções 2–3 com a suíte simulada da Seção 1. *Milestones mensuráveis:* pipeline ≥ 10 FPS na CPU de referência; 0 colisões em 1000 episódios de regressão; erro lateral médio ≤ 0,15 m; drift EKF ≤ 0,10 m/100 m; suíte de testes por condição (chuva sintética, sombra, travessia) verde no CI.

**Fase 2 — Plataforma em escala e pista fechada (meses 6–18).** Portar para shuttle em escala real em pista fechada do campus, com sensores reais e calibração extrínseca completa. *Milestones:* latência fim-a-fim p95 ≤ 300 ms medida em hardware; mapa HD de 100% das rotas-piloto; 500 km sem intervenção; MRM executada com sucesso em 100% dos testes de falha injetada (itens da Seção 5); consumo ≤ 250 W em regime.

**Fase 3 — Operação supervisionada no campus (meses 18–30).** Serviço real com operador de segurança a bordo, rotas limitadas e horários restritos, coletando dados de borda. *Milestones:* taxa de intervenção ≤ 1 a cada 50 km e decrescente; zero lesões e zero colisões com terceiros; disponibilidade ≥ 98% da janela operacional; relatório de segurança quinzenal com análise de todos os eventos de degradação.

**Fase 4 — Piloto sem condutor com assistência remota (meses 30–48).** Remoção do operador a bordo apenas nas rotas validadas, com centro de assistência remota e expansão gradual do ODD (novas rotas, crepúsculo, chuva leve). *Milestones:* certificação interna de segurança com evidências das Fases 1–3; taxa de assistência remota ≤ 1 solicitação/100 km; tempo de resposta da MRM ≤ 100 ms (p99); revisão independente e plano de resposta a incidentes auditável antes de qualquer ampliação de frota.

**Síntese.** A arquitetura proposta é deliberadamente conservadora: percepção clássica e aprendida onde há evidência medida, localização ICP/EKF ancorada a mapa prévio, planejamento por spline sob FSM verificável e controle PID com anti-windup, tudo sob supervisor de segurança com degradação monotônica. Os números dos exercícios — de 19,7 FPS do agente integrado a 0,083 m de erro final do EKF-SLAM — são tratados como linhas de base a superar, não como prova de prontidão: o L4 não se declara, demonstra-se por fase, com marcos mensuráveis e parada segura como comportamento padrão diante da dúvida.
