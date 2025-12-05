#!/bin/bash 
#PBS -N GP_1D_calc # job name 
#PBS -l nodes=1:ppn=16 # number of nodes and processors per node
#PBS -l walltime=00:15:00 # max wall time 
source ~/.bashrc 


cd /kyukon/data/gent/courses/2025/mach_learn_C003758/members/vsc46773/ml-project/
micromamba activate ml_env

python Gross_Pitaevskii_equation_1D.py