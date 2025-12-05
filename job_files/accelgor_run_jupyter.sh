#!/bin/bash 
#PBS -N start_jupyter_accelgor # job name 
#PBS -l nodes=1:ppn=12:gpus=1 # number of nodes and processors per node
#PBS -l walltime=03:00:00 # max wall time 
source ~/.bashrc 


cd /kyukon/data/gent/courses/2025/mach_learn_C003758/members/vsc46773/ml-project/
micromamba activate ml_env

jupyter lab --no-browser --ip=$(hostname) --port=8888 

ssh -L 8888:nodeXYZ:8888 vsc46773@login.hpc.ugent.be