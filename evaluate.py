import argparse
import os
import sys

# Parse args first so we can resolve paths against the ORIGINAL cwd
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument('--config', type=str, default='config.yaml')
_pre_parser.add_argument('--model_path', type=str, default=None)
_pre_args, _ = _pre_parser.parse_known_args()
_ABS_CONFIG = os.path.abspath(_pre_args.config)
_ABS_MODEL  = os.path.abspath(_pre_args.model_path) if _pre_args.model_path else None

# Now switch to src/ so all game imports and layout lookups work
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC_DIR)
sys.path.insert(0, SRC_DIR)

from pacman import ClassicGameRules
import layout
from utils.logger import Logger
import textDisplay
import graphicsDisplay

from train import load_config, create_pacman_agent, create_ghost_agents, run_custom_episode


def resolve_model_path(agent_name, config, cli_model_path):
    if cli_model_path:
        return cli_model_path

    results_dir = config['training']['results_dir']
    configured_path = config.get('evaluation', {}).get('model_path')
    if configured_path:
        configured_path = os.path.abspath(configured_path)
        if os.path.exists(configured_path):
            return configured_path
        print(f"Configured evaluation model not found, falling back: {configured_path}")

    best_path = os.path.abspath(os.path.join(results_dir, f"{agent_name}_best.pt"))
    final_path = os.path.abspath(os.path.join(results_dir, f"{agent_name}_final.pt"))
    return best_path if os.path.exists(best_path) else final_path


def resolve_ghost_mode(config, cli_ghost_mode):
    if cli_ghost_mode:
        return cli_ghost_mode
    return config.get('evaluation', {}).get('ghost_mode', config['multiagent']['mode'])

def evaluate():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--agent', type=str, default='dqn', help="q_learning, sarsa, approx_q, dqn, reinforce, ppo")
    parser.add_argument(
        '--model_path',
        type=str,
        default=None,
        help="Path to the saved model file. Defaults to evaluation.model_path, then *_best.pt, then *_final.pt",
    )
    parser.add_argument('--episodes', type=int, default=10, help="Number of games to evaluate")
    parser.add_argument('--headless', action='store_true', help="Run without graphics")
    parser.add_argument(
        '--ghost_mode',
        type=str,
        default=None,
        help="Override config multiagent.mode for evaluation, e.g. random or baseline",
    )
    parser.add_argument(
        '--stochastic_policy',
        action='store_true',
        help="Sample from stochastic policy during evaluation for policy-gradient agents",
    )
    args = parser.parse_args()
    
    # Use the pre-resolved absolute paths (resolved before chdir ran)
    config = load_config(_ABS_CONFIG)
    model_path = resolve_model_path(args.agent, config, _ABS_MODEL)
    if not model_path or not os.path.exists(model_path):
        print(f"ERROR: Model path not found: {model_path}")
        return
    
    lay = layout.getLayout(config['env']['layout'])
    if lay is None:
        print(f"ERROR: Layout '{config['env']['layout']}' not found. Check config.yaml.")
        return
    rules = ClassicGameRules(timeout=config['env']['timeout'])
    
    if args.headless:
        display = textDisplay.NullGraphics()
        rules.quiet = True
    else:
        display = graphicsDisplay.PacmanGraphics(1.0, frameTime=0.1)
        rules.quiet = False

    pacman = create_pacman_agent(args.agent, config)
    pacman.is_eval = True
    if hasattr(pacman, 'eval_stochastic'):
        pacman.eval_stochastic = args.stochastic_policy
    
    ghost_mode = resolve_ghost_mode(config, args.ghost_mode)
    print(f"Evaluation config: {_ABS_CONFIG}")
    print(f"Evaluation model:  {model_path}")
    print(f"Evaluation layout: {config['env']['layout']}")
    print(f"Evaluation ghosts: {config['env']['num_ghosts']}")
    print(f"Evaluation ghost mode: {ghost_mode}")
    if hasattr(pacman, 'eval_stochastic'):
        print(f"Stochastic policy eval: {pacman.eval_stochastic}")

    # Needs to be called with a state to initialize network input shapes if using dl agent.
    ghosts = create_ghost_agents(config['env']['num_ghosts'], ghost_mode, config)
    
    # We must start a dummy game to let initialize network trigger before load
    test_game = rules.newGame(lay, pacman, ghosts, textDisplay.NullGraphics(), quiet=True, catchExceptions=False)
    for agent in test_game.agents:
        if hasattr(agent, 'registerInitialState'):
            agent.registerInitialState(test_game.state.deepCopy())
    
    # Load
    if hasattr(pacman, 'load') and model_path:
        pacman.load(model_path)
    
    scores = []
    wins = []
    
    print(f"Starting evaluation of {args.agent} for {args.episodes} episodes...")
    
    for i in range(args.episodes):
        ghosts = create_ghost_agents(config['env']['num_ghosts'], ghost_mode, config)
        if ghost_mode == 'hierarchical':
            for j, ghost in enumerate(ghosts):
                if hasattr(ghost, 'load'):
                    ghost_path = os.path.join("results", "hierarchical_ghost", f"hierarchical_ghost_{j+1}.pkl")
                    if os.path.exists(ghost_path):
                        ghost.load(ghost_path)
                        
        game = rules.newGame(lay, pacman, ghosts, display, quiet=args.headless, catchExceptions=False)
        score, is_win, _, _ = run_custom_episode(
            game,
            pacman,
            ghosts,
            rules,
            is_eval=True,
            agent_type=args.agent,
            max_steps=config['training'].get('max_steps_per_episode', 1000),
        )
        scores.append(score)
        wins.append(is_win)
        
        print(f"Eval Episode {i+1} - Score: {score}, Win: {is_win}")
        
    avg_score = sum(scores) / len(scores)
    win_rate = sum(wins) / len(wins)
    
    print("\n--- Evaluation Results ---")
    print(f"Average Score: {avg_score:.2f}")
    print(f"Win Rate:      {win_rate*100:.2f}%")

if __name__ == '__main__':
    evaluate()
