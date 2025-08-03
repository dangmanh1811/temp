#! /bin/bash

for domain in Domain1 Domain2 Domain4
do
	python .py --dataset $domain
done