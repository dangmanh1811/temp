#! /bin/bash

for domain in "Domain1" "Domain2" "Domain4"
do
	echomain: $domain"
	python tent_with_visualization.py --dataset $domain
done
