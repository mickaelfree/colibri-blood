# Kernels GPU en Blood

Ce paquet contient les fonctions qui s’exécutent sur la carte et un générateur de code en Blood. Le paquet [du moteur](../blood) utilise les mêmes programmes GPU dans Colibri Blood et Llama Blood.

| Programme | Implémentation | Travail |
| --- | --- | --- |
| 0, 1, 12 à 17 | [matrices.blood](matrices.blood) | Réorganisation des blocs GGML et projections F32, Q4_K, Q5_K, Q6_K sur un ou quatre tokens |
| 2 à 5 | [attention.blood](attention.blood) | RMSNorm, SwiGLU, rotation des positions, cache KV, attention causale |
| 6 à 10 | [recurrent.blood](recurrent.blood) | Convolution, Gated DeltaNet, normalisation de la porte et argmax |
| 11 | [projections.blood](projections.blood) | Projections séparées F32 et K-quants, experts int8 de Colibri |
| Primitives | [math.blood](math.blood), [ops.blood](ops.blood) | Opérations scalaires, réductions et contrat des opérations de groupe |

## Poids résidents

Le graphe conserve les facteurs FP16 et les échelles entières des blocs GGUF au lieu de développer les seize coefficients en FP32 au chargement. Les multiplications retrouvent les mêmes facteurs FP32 dans les registres au moment de la projection. La taille des blocs en mémoire vidéo change sans modifier le GGUF sur disque.

| Format | Octets du GGUF par bloc de 256 | Graphe 0.4 | Graphe 0.5 | Réduction du bloc résident |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 144 | 192 | 160 | 16,7 % |
| Q5_K | 176 | 224 | 192 | 14,3 % |
| Q6_K | 210 | 256 | 224 | 12,5 % |

Le cache KV, les activations, les paramètres F32 et les tampons de transfert sont inchangés. Le [pilote du graphe](../blood/gpu_graph.blood) calcule la taille des allocations à partir du format. Les noms CUDA `graph_v2_*` et les fichiers Vulkan `v2-*.spv` empêchent un exécutable 0.5 de charger un kernel 0.4 dont les offsets seraient incompatibles. Mets les exécutables et les deux programmes GPU à jour ensemble.

## Compilation

Depuis la racine du dépôt sous Linux, utilise `./build-blood.sh llama cuda vulkan`. Pour compiler seulement les programmes GPU, utilise `make -C blood/gpu cuda vulkan`. La cible CUDA par défaut est `sm_75`. Tu peux la modifier avec `CUDA_ARCH`. La construction vérifie les sources du paquet avec Blood 0.0.26 avant de construire `kernelc`.

Le compilateur Blood standard ne fournit pas de cible GPU prête à l’emploi pour ces kernels. Ce dépôt fournit un [générateur spécialisé](main.blood) et [l’adaptation aux deux cibles](target.blood). Le générateur parcourt les fonctions Blood, spécialise les points d’entrée et traduit les opérations du service `Warp`. Le code intermédiaire utilise la syntaxe CUDA C++ ou GLSL. Il est produit dans `blood/gpu/.build/`. Les compilateurs `nvcc` et `glslc` produisent respectivement le fatbinary et les modules SPIR-V. L’inférence charge ces fichiers depuis le dossier de l’exécutable sans compiler de code à la volée.

Ce générateur accepte un sous-ensemble de Blood destiné à ces fichiers. Il ne traite pas des programmes Blood arbitraires. Il est sensible à la mise en forme. Les fonctions de calcul utilisent des scalaires 32 bits, des tableaux locaux de taille constante, les tampons déclarés dans la signature et les primitives de groupe. Chaque instruction occupe une ligne. Les déclarations sont de la forme `let nom: type = valeur`. Les boucles `for` de petite taille sont déroulées. Utilise `while` pour les boucles dynamiques. Le générateur ne reproduit pas les vérifications de bornes de l’exécution CPU. Le [constructeur de graphe](../blood/graph.blood) et les pilotes contrôlent les tailles et les offsets avant soumission.

## Vérification

Dans le dossier `blood-gpu/`, utilise une base de compilation distincte de celle du moteur.

```sh
export BLOOD_DB="$(mktemp -d)"
blood load .
blood check
blood lint
blood test --engine native
blood test --engine native --release
```

Les tests natifs exécutent notamment la même fonction SwiGLU que le générateur traduit. Les opérations synchronisées sont vérifiées sur les vrais pilotes. Après compilation depuis la racine, exécute les contrôles suivants.

```sh
GPU_LIB_DIR="$PWD/dist-blood" GPU_SMOKE_LARGE=1 blood/tools/gpu-smoke.sh
python3 blood/tools/graph_smoke.py ./dist-blood/colibri-blood "$Q3" qwen3-0.6b-q4_k_m
python3 blood/tools/graph_smoke.py ./dist-blood/colibri-blood "$Q35" qwen3.5-0.8b-q4_k_m
python3 blood/tools/graph_smoke.py ./dist-blood/colibri-blood "$Q25" qwen2.5-1.5b-instruct-q4_k_m
```

[Résultats de la comparaison avec llama.cpp et Blood 0.4](../blood/KERNEL-BENCHMARKS.md)
