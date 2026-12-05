"""
Demonstração de Reinforcement Learning: um agente aprende, por tentativa e
erro, a pular obstáculos no momento certo — sem que ninguém programe a regra
"se o obstáculo estiver alto, pule" diretamente.

Fluxo: estado -> ação -> recompensa -> próximo estado -> aprendizado.
Repetido por milhares de episódios até a política (a estratégia de ação do
agente) convergir.

Execute com:
    python main.py
"""

import time

from environment import JumpEnvironment, ACTION_JUMP
from q_learning import QLearningAgent

TRAINING_EPISODES = 3000
TEST_EPISODES = 5
PRINT_EVERY = 100


def run_episode(env, agent, training):
    """Roda um episódio completo (do reset até done=True) e devolve a soma
    de recompensas obtidas."""
    state = env.reset()
    total_reward = 0.0

    while True:
        action = agent.choose_action(state, training=training)
        next_state, reward, done = env.step(action)

        if training:
            agent.learn(state, action, reward, next_state, done)

        state = next_state
        total_reward += reward

        if done:
            return total_reward


def train(env, agent):
    for episode in range(1, TRAINING_EPISODES + 1):
        total_reward = run_episode(env, agent, training=True)
        agent.decay_exploration()

        if episode % PRINT_EVERY == 0:
            print(
                f"Episódio {episode:4d} | recompensa {total_reward:7.1f} | "
                f"epsilon {agent.epsilon:.3f} | estados conhecidos: {len(agent.q_table)}"
            )


def test(env, agent):
    print("\nTestes (sem exploração — só a política aprendida):")
    for i in range(1, TEST_EPISODES + 1):
        total_reward = run_episode(env, agent, training=False)
        print(f"  Teste {i}: recompensa = {total_reward:.1f}")


def demo_with_render(env, agent):
    """Roda um episódio mostrando cada passo em ASCII, para ver a política
    aprendida "jogando" de verdade em vez de só olhar um número final."""
    print("\nDemonstração visual (política aprendida, sem exploração):\n")
    state = env.reset()

    for step in range(1, 26):
        env.render()
        action = agent.choose_action(state, training=False)
        print("ação:", "PULAR" if action == ACTION_JUMP else "esperar", "\n")
        state, reward, done = env.step(action)
        time.sleep(0.2)

        if done:
            resultado = "colidiu" if reward == -100.0 else "limite de passos atingido"
            print(f"Episódio terminou ({resultado}) no passo {step}.")
            break


def main():
    env = JumpEnvironment()
    agent = QLearningAgent(action_count=2)

    print(f"Treinando por {TRAINING_EPISODES} episódios...\n")
    train(env, agent)

    test(env, agent)
    demo_with_render(env, agent)


if __name__ == "__main__":
    main()
