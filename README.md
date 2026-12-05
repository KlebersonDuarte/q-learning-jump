# Reinforcement Learning (Q-Learning do zero)

Um agente aprende, por tentativa e erro, a pular obstáculos no momento
certo — sem que ninguém programe a regra diretamente. É uma continuação
natural do projeto **EvoAI Agent**: lá a IA evoluía uma população de redes
ao longo de gerações; aqui um único agente aprende sozinho, ajustando
estimativas de valor a cada passo que dá.

## Estrutura

```text
q-learning-jump/
├── main.py           # loop de treino, testes e demonstração visual
├── environment.py     # o "mundo": regras do jogo e recompensas
├── q_learning.py       # o agente: a Q-Table e a equação de Bellman
└── README.md
```

## Executar

```bash
python main.py
```

## O ambiente

O agente fica numa pista vertical e precisa pular obstáculos que se
aproximam em alturas variadas. Pular só funciona estando no chão (sem pulo
duplo). O estado é discretizado em 4 números (distância até o obstáculo,
altura do agente, direção da velocidade, altura do obstáculo) — o suficiente
para caber numa Q-Table simples, sem precisar de rede neural.

Recompensas:

| Evento                        | Recompensa |
| ------------------------------ | ---------: |
| Cada passo de tempo            |       +1   |
| Passar por um obstáculo        |      +20   |
| Colidir com um obstáculo       |     −100   |

## Q-Learning

A ideia central: manter uma tabela de valores `Q(estado, ação)` — "o quanto
de recompensa futura eu espero se tomar esta ação neste estado?" — e
atualizá-la a cada passo com a equação de Bellman:

```text
Q(s,a) <- Q(s,a) + alpha * [r + gamma * max Q(s',a') - Q(s,a)]
```

- `alpha` (taxa de aprendizado): quanto uma nova experiência pesa sobre o
  que já foi aprendido.
- `gamma` (fator de desconto): quanto recompensas futuras importam frente à
  recompensa imediata.
- `max Q(s',a')`: a melhor estimativa de valor do próximo estado.

## Exploração vs. aproveitamento

No começo, o agente não sabe nada, então **explorar** (tentar ações
aleatórias) é mais valioso que **aproveitar** (usar o que já aprendeu). O
parâmetro `epsilon` começa em 1.0 (100% aleatório) e decai a cada episódio
até um mínimo de 0.05 — assim o agente nunca para completamente de explorar,
mas passa a confiar cada vez mais na política aprendida.

## O que observar ao rodar

1. A recompensa por episódio sobe conforme `epsilon` cai (o agente erra
   menos porque está usando o que aprendeu, não tentando aleatoriamente).
2. Nos testes finais (sem exploração), a recompensa deve ficar
   consistentemente alta.
3. A demonstração visual no final mostra, passo a passo em ASCII, a
   política aprendida jogando de verdade.

## Depois deste projeto

O projeto **Autonomous Agent** troca "aprender por tentativa e erro" por
"planejar explicitamente" — outra forma bem diferente de tomar decisões.
Mais adiante, RL "de verdade" (com redes neurais em vez de uma tabela) usa
Deep Q-Networks, que fica fácil de entender depois de já ter implementado a
Q-Table na mão aqui.
