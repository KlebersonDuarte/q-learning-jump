"""
Ambiente de Reinforcement Learning: um jogo simples de "pular o obstáculo".

Este módulo representa o *mundo* — as regras físicas e o que conta como
recompensa ou punição. Ele não sabe nada sobre como decidir a próxima ação;
isso é trabalho do agente (veja q_learning.py).

Estado discretizado
--------------------
Para usar uma Q-Table (um dicionário simples, sem redes neurais), o estado
contínuo do jogo precisa virar um número finito de "caixinhas" (buckets).
O estado devolvido por `step()`/`reset()` é uma tupla com 4 valores:

    (distância até o obstáculo,  altura do agente,
     direção da velocidade,      altura do obstáculo)

- distância: 0 a 4 (qualquer distância maior que 4 conta como "longe",
  já que só importa decidir quando o obstáculo está próximo).
- altura do agente: 0 a 3.
- direção da velocidade: 0 = caindo, 1 = parado/no topo, 2 = subindo.
- altura do obstáculo: 0, 1 ou 2 (em qual "pista" o obstáculo está).
"""

import random

ACTION_WAIT = 0
ACTION_JUMP = 1
ACTIONS = (ACTION_WAIT, ACTION_JUMP)

JUMP_VELOCITY = 2
GROUND_HEIGHT = 1
MAX_STEPS_PER_EPISODE = 100

REWARD_PER_STEP = 1.0
REWARD_CLEAR_OBSTACLE = 20.0
REWARD_COLLISION = -100.0


class JumpEnvironment:
    """Um agente parado numa pista precisa pular obstáculos que chegam a
    diferentes alturas. Pular só funciona se o agente estiver no chão."""

    def reset(self):
        self.height = GROUND_HEIGHT
        self.velocity = 0
        self.distance_to_obstacle = random.randint(4, 8)
        self.obstacle_height = random.randint(0, 2)
        self.steps = 0
        return self._state()

    def _state(self):
        return (
            min(self.distance_to_obstacle, 4),
            min(max(self.height, 0), 3),
            min(max(self.velocity + 1, 0), 2),
            self.obstacle_height,
        )

    def step(self, action):
        """Aplica uma ação (ACTION_WAIT ou ACTION_JUMP) e avança um passo de
        tempo. Retorna (novo_estado, recompensa, terminou)."""
        self.steps += 1

        if action == ACTION_JUMP and self.height == GROUND_HEIGHT:
            self.velocity = JUMP_VELOCITY

        # Física simples: a "gravidade" reduz a velocidade em 1 a cada
        # passo, e a altura muda de acordo com a velocidade atual.
        self.height += self.velocity
        self.velocity -= 1

        if self.height < GROUND_HEIGHT:
            self.height = GROUND_HEIGHT
            self.velocity = 0

        self.distance_to_obstacle -= 1
        reward = REWARD_PER_STEP
        done = False

        if self.distance_to_obstacle <= 0:
            if self.height == self.obstacle_height:
                # Colidiu: mesma altura do agente e do obstáculo quando a
                # distância chegou a zero.
                return self._state(), REWARD_COLLISION, True

            # Passou pelo obstáculo: ganha um bônus e um novo obstáculo
            # aparece mais à frente, em uma altura aleatória.
            reward = REWARD_CLEAR_OBSTACLE
            self.distance_to_obstacle = random.randint(4, 8)
            self.obstacle_height = random.randint(0, 2)

        timed_out = self.steps >= MAX_STEPS_PER_EPISODE
        return self._state(), reward, done or timed_out

    def render(self):
        """Desenho ASCII simples do estado atual: uma pista vertical com o
        agente (A) e, se estiver perto o bastante, o obstáculo (#).

        A pista vai até a altura 4 porque é até onde o agente chega no auge
        de um pulo — os obstáculos só aparecem nas alturas 0-2, mas o agente
        passa por alturas maiores.
        """
        lanes = []
        for row in (4, 3, 2, 1, 0):
            agent_here = "A" if self.height == row else " "
            obstacle_here = (
                "#" if 0 <= self.distance_to_obstacle <= 1 and self.obstacle_height == row
                else " "
            )
            lanes.append(f"{row} |{agent_here}{obstacle_here}")
        lanes.append("  +--")
        print("\n".join(lanes))
