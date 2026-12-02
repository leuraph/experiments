import subprocess

template = """#!/bin/bash
#!/bin/bash
#------------------------
#SBATCH --account=paygo
#SBATCH --wckey=math_applnummath
#------------------------
#SBATCH --job-name="NCG"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=1G
#SBATCH --time=96:00:00
#SBATCH --partition=epyc2

# Email when done or failed
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=raphael.leu@unibe.ch

module purge
module load Workspace_Home

source .venv/bin/activate
{command}
"""

# Read commands from file
with open("experiments_problem_5.txt") as f:
    commands = [line.strip() for line in f if line.strip()]

for i, cmd in enumerate(commands, start=1):
    # Fill in the placeholders
    job_script = template.format(command=cmd)

    # Write to a temporary sbatch file
    script_name = f"tmp{i}.sh"
    with open(script_name, "w") as f:
        f.write(job_script)

    # Submit with sbatch
    subprocess.run(["sbatch", script_name])

    # Optional: remove the temp file after submission
    # os.remove(script_name)