"""
Agente de Q-Learning, implementado do zero com uma Q-Table (dicionário).

Q-Learning aprende o valor esperado (a "qualidade", daí o nome Q) de cada
par (estado, ação): o quanto de recompensa futura esperar se o agente tomar
aquela ação naquele estado e continuar agindo bem depois disso.

A regra de atualização (equação de Bellman) é:

    Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]

Onde:
    alpha (taxa de aprendizado) — o quanto cada nova experiência pesa sobre
        o que já foi aprendido.
    gamma (fator de desconto)   — o quanto recompensas futuras importam
        comparadas à recompensa imediata.
    max_a' Q(s', a')            — a melhor estimativa de valor do próximo
        estado, assumindo que o agente vai agir da melhor forma possível
        dali em diante.
"""

import random
from collections import defaultdict


class QLearningAgent:
    def __init__(
        self,
        action_count,
        learning_rate=0.15,
        discount_factor=0.95,
        exploration_rate=1.0,
        exploration_min=0.05,
        exploration_decay=0.995,
    ):
        self.action_count = action_count
        self.alpha = learning_rate
        self.gamma = discount_factor

        # Exploração vs. aproveitamento (exploration vs. exploitation): no
        # início, o agente não sabe nada, então vale a pena tentar ações
        # aleatórias para descobrir o que funciona. Com o tempo, `epsilon`
        # diminui e o agente passa a confiar mais no que já aprendeu.
        self.epsilon = exploration_rate
        self.epsilon_min = exploration_min
        self.epsilon_decay = exploration_decay

        # Q-Table: um dicionário de estado -> lista de valores (um por
        # ação). `defaultdict` cria a entrada automaticamente (com zeros)
        # na primeira vez que um estado novo é visto, sem precisar
        # pré-cadastrar todos os estados possíveis de antemão.
        self.q_table = defaultdict(lambda: [0.0] * action_count)

    def choose_action(self, state, training=True):
        """Política epsilon-greedy: durante o treino, escolhe uma ação
        aleatória com probabilidade `epsilon` (exploração); caso contrário
        (ou fora do treino), escolhe a ação com maior valor conhecido para
        este estado (aproveitamento)."""
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_count)

        action_values = self.q_table[state]
        return max(range(self.action_count), key=lambda a: action_values[a])

    def learn(self, state, action, reward, next_state, done):
        """Aplica a equação de Bellman para atualizar Q(state, action)."""
        if done:
            # Não há "próximo estado" a considerar quando o episódio acaba
            # aqui — o valor alvo é só a recompensa recebida agora.
            target = reward
        else:
            target = reward + self.gamma * max(self.q_table[next_state])

        current = self.q_table[state][action]
        self.q_table[state][action] = current + self.alpha * (target - current)

    def decay_exploration(self):
        """Chamado ao final de cada episódio: reduz `epsilon` aos poucos,
        até o mínimo definido em `exploration_min`."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
