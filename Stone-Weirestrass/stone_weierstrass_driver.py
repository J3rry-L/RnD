import numpy as np
import matplotlib.pyplot as plt

from stone_weierstrass import compute_proxy_bid_function

# Score Functions
def rho_linear(x):
    return x + 0.1

def rho_square(x):
    return x**2 + 0.1

def rho_cube(x):
    return x**3 + 0.1

def rho_sqrt(x):
    return np.sqrt(np.clip(x, 0, None)) + 0.1

def rho_log(x):
    return np.log1p(np.clip(x, -0.999, None)) / np.log(2) + 0.1

def rho_exp(x):
    return np.exp(np.log(2) * x) - 1 + 0.1

rho_functions = {
    "ρ(b)=b+ϵ": rho_linear,
    "ρ(b)=b²+ϵ": rho_square,
    "ρ(b)=b³+ϵ": rho_cube,
    "ρ(b)=√b+ϵ": rho_sqrt,
    "ρ(b)=ln(1+b)/ln(2)+ϵ": rho_log,
    "ρ(b)=exp(b ln(2))-1+ϵ": rho_exp,
}

def main():
    plt.figure(figsize=(8, 6))

    for name, rho in rho_functions.items():
        v, b, mu, _ = compute_proxy_bid_function(
            rho,
            n=5,
            degree=6,
            grid_size=200,
        )
        plt.plot(v, b, label=name)

    plt.xlabel("Valuation (v)")
    plt.ylabel("Proxy Bid (~b(v))")
    plt.title("Proxy Bidding Functions via Stone-Weierstrass Approximation (ϵ=0.1)")

    plt.legend()
    plt.grid(True)

    plt.savefig("stone_weierstrass_proxy_bids.png", dpi=300)
    plt.show()

    # Plot the original score functions for reference
    plt.figure(figsize=(8, 6))
    x = np.linspace(0, 1, 400)
    for name, rho in rho_functions.items():
        y = rho(x) - 0.1   # remove ε for visualization
        plt.plot(x, y, label=name[:-2])

    plt.xlabel("b")
    plt.ylabel("ρ(b)")
    plt.title("Score Functions on [0,1]")

    plt.legend()
    plt.grid(True)

    plt.savefig("rho_functions.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    main()