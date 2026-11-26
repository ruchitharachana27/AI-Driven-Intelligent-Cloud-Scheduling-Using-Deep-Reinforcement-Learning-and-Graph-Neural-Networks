import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import deque

from environment.digital_twin_env import DigitalTwinEnv
from models.dqn_model import DQNAgent
from database.influx_logger import TelemetryLogger
from database.postgres_db import GroundStationDB

EPISODES   = 50
BATCH_SIZE = 16
SAVE_PATH  = "dqn_model.pth"
LOG_EVERY  = 1


def train():
    print("=" * 60)
    print("  COGNITIVE SATELLITE DOWNLINK - DIGITAL TWIN TRAINING")
    print("  ISRO Internship Project")
    print("=" * 60)

    env = DigitalTwinEnv()
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    print(f"\n📡 Environment: {state_size} state dims | {action_size} actions")

    agent = DQNAgent(state_size, action_size)
    print(f"🤖 DQN+GNN Agent initialized")
    print(f"   Parameters: {sum(p.numel() for p in agent.model.parameters()):,}")

    telemetry = TelemetryLogger()
    gsdb = GroundStationDB()

    reward_history  = []
    latency_history = []
    signal_history  = []
    loss_history    = []
    epsilon_history = []
    best_reward     = -float('inf')
    recent_rewards  = deque(maxlen=20)

    action_names = ["maintain", "boost_signal", "switch_freq", "compress", "switch_gs"]

    print(f"\n🚀 Starting training for {EPISODES} episodes...\n")

    for episode in range(1, EPISODES + 1):
        state, _ = env.reset()
        state = np.array(state, dtype=np.float32)
        total_reward    = 0
        ep_latencies    = []
        ep_signals      = []
        ep_losses       = []
        action_counts   = [0] * action_size

        for step in range(env.max_steps):
            action = agent.act(state)
            action_counts[action] += 1

            next_state, reward, done, truncated, info = env.step(action)
            next_state = np.array(next_state, dtype=np.float32)
            agent.remember(state, action, reward, next_state, done)

            loss = agent.replay(BATCH_SIZE)
            if loss:
                ep_losses.append(loss)

            telemetry.log_step(
                episode, step, state, action, reward,
                info.get("ground_station", "unknown")
            )
            state,_=env.reset()
            ep_latencies.append(float(state[2]))
            ep_signals.append(state[0])
            total_reward += reward
            state = next_state

            if done:
                break

        avg_latency = np.mean(ep_latencies)
        avg_signal  = np.mean(ep_signals)
        avg_loss    = np.mean(ep_losses) if ep_losses else 0

        reward_history.append(total_reward)
        latency_history.append(avg_latency)
        signal_history.append(avg_signal)
        loss_history.append(avg_loss)
        epsilon_history.append(agent.epsilon)
        recent_rewards.append(total_reward)

        telemetry.log_episode_summary(
            episode, total_reward, avg_latency,
            avg_signal, agent.epsilon, avg_loss
        )
        gsdb.log_session(episode, "multi", avg_latency, total_reward)

        if total_reward > best_reward:
            best_reward = total_reward
            torch.save(agent.model.state_dict(), SAVE_PATH)

        if episode % LOG_EVERY == 0 or episode == 1:
            avg_recent = np.mean(recent_rewards)
            best_action = action_names[np.argmax(action_counts)]
            print(
                f"Ep {episode:4d}/{EPISODES} | "
                f"Reward: {total_reward:7.2f} | "
                f"Avg(20): {avg_recent:7.2f} | "
                f"Latency: {avg_latency:6.1f}ms | "
                f"Signal: {avg_signal:5.1f} | "
                f"ε: {agent.epsilon:.3f} | "
                f"Loss: {avg_loss:.4f} | "
                f"Best: {best_action}"
            )

    print("\n📊 Generating results plots...")
    plot_results(reward_history, latency_history,
                 signal_history, loss_history, epsilon_history)

    print(f"\n✅ Training complete!")
    print(f"   Best reward : {best_reward:.2f}")
    print(f"   Model saved : {SAVE_PATH}")

    telemetry.close()
    gsdb.close()
    return agent, reward_history, latency_history


def plot_results(rewards, latencies, signals, losses, epsilons):
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        "Cognitive Satellite Downlink - DQN+GNN Training Results\nISRO Digital Twin Project",
        fontsize=14, fontweight='bold'
    )

    gs = gridspec.GridSpec(2, 3, figure=fig)
    window = min(20, len(rewards))

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(rewards, alpha=0.4, color='steelblue', label='Reward')
    ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
    ax1.plot(range(window-1, len(rewards)), ma, color='red', linewidth=2, label=f'MA({window})')
    ax1.set_title('Total Reward per Episode')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(latencies, color='orange', alpha=0.6)
    ml = np.convolve(latencies, np.ones(window)/window, mode='valid')
    ax2.plot(range(window-1, len(latencies)), ml, color='darkred', linewidth=2)
    ax2.set_title('Average Latency (ms)')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Latency (ms)')
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(signals, color='green', alpha=0.6)
    ms = np.convolve(signals, np.ones(window)/window, mode='valid')
    ax3.plot(range(window-1, len(signals)), ms, color='darkgreen', linewidth=2)
    ax3.set_title('Average Signal Strength')
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Signal (dB)')
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(losses, color='red', alpha=0.7)
    ax4.set_title('Training Loss')
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Loss')
    ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(epsilons, color='purple')
    ax5.set_title('Epsilon Decay')
    ax5.set_xlabel('Episode')
    ax5.set_ylabel('Epsilon')
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(gs[1, 2])
    first_q = np.mean(latencies[:len(latencies)//4])
    last_q  = np.mean(latencies[3*len(latencies)//4:])
    improvement = ((first_q - last_q) / first_q) * 100
    bars = ax6.bar(
        ['Initial\nLatency', 'Final\nLatency'],
        [first_q, last_q],
        color=['#ff6b6b', '#51cf66'], width=0.4
    )
    ax6.set_title(f'Latency Improvement: {improvement:.1f}%')
    ax6.set_ylabel('Avg Latency (ms)')
    for bar, val in zip(bars, [first_q, last_q]):
        ax6.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1,
                 f'{val:.1f}ms', ha='center', fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("   Saved: training_results.png")


if __name__ == "__main__":
    train()