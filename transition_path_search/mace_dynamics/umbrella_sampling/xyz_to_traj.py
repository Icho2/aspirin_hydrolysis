from glob import glob
from ase.io import read, write
from ase.io.trajectory import Trajectory

# List all xyz files
xyz_files = glob("*4000.0.xyz")

# Method 1: Using Trajectory writer (Recommended for appending)
with Trajectory('combined.traj', mode='w') as traj:
    for filename in xyz_files:
        # Read each xyz file; index=':' reads all frames if multi-frame
        atoms_list = read(filename, index=':')
        for atoms in atoms_list:
            traj.write(atoms)

# Method 2: Using ase.io.write with a list
all_atoms = []
for filename in xyz_files:
    all_atoms += read(filename, index=':')
write('combined.traj', all_atoms)
