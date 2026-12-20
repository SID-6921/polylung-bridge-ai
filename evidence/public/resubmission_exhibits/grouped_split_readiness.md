# Exhibit C: grouped-split protocol, ready for the paired benchmark

Reviewer 3's shortcut-learning concern: each polymer's reference particles
likely come from one stock and one imaging session, so a model can learn the
session instead of the polymer. The project already built and tested the fix
for this, on a different task, and the same method applies directly once
Dr. Ram's paired SEM/EDS/microFTIR particles exist.

## What already exists

`scripts/sem_shape_prepare_grouped.py` assigns every source product and
imaging session to exactly one split (train, val, or test), so no session
appears in more than one split. This was built and run on the public SEM
shape-classification dataset (`evidence/public/sem_shape_grouped/README.md`),
where it replaced a flawed same-session split that gave an invalid 100%
accuracy on all three architectures.

## How this applies to Aim 1

Once particles exist, assign them to splits by source stock and imaging
session, not by image, using the same script's group-assignment logic. This
directly answers Reviewer 3's concern: no held-out particle will come from the
same physical sample batch or SEM session as a training particle.

## One honest limitation carried over

The shape-classification run showed that even a group-disjoint split can still
be confounded if only one or two groups exist per class (a model can fit one
held-out session's lighting or background instead of true morphology). Aim
1's plan should specify at least two distinct source stocks and imaging
sessions per polymer class in the held-out split, not just one, so this
confound cannot recur on the real benchmark.
