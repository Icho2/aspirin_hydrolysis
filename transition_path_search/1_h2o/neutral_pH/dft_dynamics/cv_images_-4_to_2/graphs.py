from ase.io import read
import plotly.express as px
import numpy as np

traj_0 = read("0/computed_singlepoint_energies.traj", index=":")
traj_1 = read("1/computed_singlepoint_energies.traj", index=":")
traj_2 = read("2/computed_singlepoint_energies.traj", index=":")
traj_3 = read("3/computed_singlepoint_energies.traj", index=":")
traj_4 = read("4/computed_singlepoint_energies.traj", index=":")

energies_0 = [atoms.get_potential_energy() for atoms in traj_0]
energies_1 = [atoms.get_potential_energy() for atoms in traj_1]
energies_2 = [atoms.get_potential_energy() for atoms in traj_2]
energies_3 = [atoms.get_potential_energy() for atoms in traj_3]
energies_4 = [atoms.get_potential_energy() for atoms in traj_4]

energies = np.array([energies_0, energies_1, energies_2, energies_3, energies_4])
energies -= energies.min()
fig = px.scatter(x=[i for i in range(len(energies_4))], y=energies)
fig.show()
