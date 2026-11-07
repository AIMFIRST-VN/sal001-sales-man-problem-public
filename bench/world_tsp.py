"""Write World TSP regional windows as TSPLIB EUC_2D instances (coordinates in metres).
usage: world_tsp.py N SEED [N SEED ...]   -> instances/world<N/1000>k.tsp"""
import os, sys
import world

if __name__ == '__main__':
    ll = world.load(); a = sys.argv[1:]
    for n, seed in zip(map(int, a[::2]), map(int, a[1::2])):
        p, _ = world.sample(n, seed, ll)
        p = (p - p.min(0)) * 1000
        name = f'world{n // 1000}k'
        with open(os.path.join(os.path.dirname(world.HERE), 'instances', name + '.tsp'), 'w') as f:
            f.write(f'NAME : {name}\nCOMMENT : World TSP window, {n} nearest to a random location (seed {seed})\n'
                    f'TYPE : TSP\nDIMENSION : {n}\nEDGE_WEIGHT_TYPE : EUC_2D\nNODE_COORD_SECTION\n')
            f.write(''.join(f'{i + 1} {x:.0f} {y:.0f}\n' for i, (x, y) in enumerate(p)) + 'EOF\n')
        print(name, n)
