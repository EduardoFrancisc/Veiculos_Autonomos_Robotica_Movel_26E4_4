import numpy as np

def discounted_return(rewards, gamma=0.99):
    """Calcula G_t = r_t + gamma*r_(t+1) + ... para uma sequência finita."""
    total=0.0
    for t,reward in enumerate(rewards):
        total += (gamma**t)*float(reward)
    return total

def main():
    rewards=[0.2,0.2,-1.0,0.4,0.4]
    print("Recompensas por step:",rewards)
    for gamma in (0.0,0.5,0.9,0.99,1.0):
        print(f"gamma={gamma:.2f} -> retorno descontado={discounted_return(rewards,gamma):.3f}")
    print("Gamma menor prioriza recompensas próximas; gamma próximo de 1 considera mais o futuro.")

if __name__=="__main__":
    main()
