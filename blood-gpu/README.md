# Kernels GPU en Blood

Ce paquet contient les fonctions qui s’exécutent sur la carte et un générateur de code en Blood. Le paquet [du moteur](../blood) utilise les mêmes programmes GPU dans Colibri Blood et Llama Blood.

## Choix du calcul

Le [plan du modèle](../blood/graph.blood) vérifie les dimensions, le type des poids, les extensions du pilote et le budget mémoire. Avec `--stats`, la ligne `Resident GPU graph` précise le chemin actif. `--graph on` exige un graphe résident. Il accepte aussi le chemin général.

| Chemin | Programmes | Sources principales |
| --- | --- | --- |
| Commun aux deux pilotes | 0 à 17 | [Matrices et disposition des poids](matrices.blood), [attention](attention.blood), [récurrence et argmax](recurrent.blood), [projections séparées et experts int8](projections.blood) |
| CUDA `mma` | 18 à 46 | [Q4_K, Q5_K, Q6_K et Q8_0](tensor_k.blood), [normalisation](tensor_norm.blood), [attention](tensor_attention.blood), [attention par paires de têtes](tensor_context.blood), [récurrence](tensor_delta.blood) |
| Vulkan `cooperative` | 18 à 78 | [Projections](vk_k.blood), [matrices du prompt](vk_prompt.blood), [attention](vk_attention.blood), [attention coopérative](vk_context.blood), [récurrence](vk_delta.blood), [calcul par blocs](vk_chunk.blood) |

Ces numéros identifient les variantes compilées. Plusieurs variantes partagent la même fonction Blood, avec une largeur de tête, une quantification ou un nombre de lignes différent. Les opérations du [graphe général](../blood/gpu_graph.blood) restent disponibles pour les modèles ou les périphériques incompatibles avec les variantes matricielles.

- **CUDA** utilise les instructions de produit scalaire entier et les unités matricielles à partir de `sm_75`. Le [plan CUDA](../blood/tensor_schedule.blood) détermine les partitions du produit et la taille des blocs d’attention en fonction des dimensions, des têtes partagées et du nombre de multiprocesseurs.
- **Vulkan** vérifie les [capacités du pilote NVIDIA](../blood/vk_tensor.blood) avant d’activer les matrices coopératives. Le moteur crée les pipelines nécessaires lors de l’enregistrement du graphe. Les [réductions](../blood/vk_schedule.blood) respectent les limites de chaque projection, même après fusion. Pour Qwen3.5, les segments d’au moins 64 positions peuvent utiliser des produits BF16 accumulés en FP32 et une résolution triangulaire par blocs de 16. Cette variante exige les formats de matrices appropriés.
- **Les deux chemins matriciels** conservent les clés et valeurs en FP16. Le [traitement du prompt](../blood/tensor_graph.blood) choisit des blocs de 32, 128 ou 512 lignes selon la longueur et la géométrie du modèle. Les deux tailles supérieures sont réservées aux modèles denses compatibles. Le modèle récurrent conserve les blocs de 32 lignes et ses points de sauvegarde. Le calcul des réductions tient compte du découpage de la requête en segments de 512 positions. En génération gloutonne, la [vérification de propositions](../blood/lookup.blood) permet de réutiliser les poids pour plusieurs positions. Le moteur vérifie chaque proposition avec le modèle et arrête la validation au premier désaccord.

Les blocs de 128 et 512 lignes partagent les activations transposées entre les projections. Le graphe réutilise la mémoire du classifieur jusqu’à la sélection de la dernière ligne. Sur CUDA, deux têtes qui partagent les mêmes clés et valeurs peuvent traiter quatre positions ensemble. Sur Vulkan, le programme 72 utilise un groupe de 256 threads pour 64 positions lorsque toute l’attention tient dans une seule réduction. Il demande Vulkan 1.3, `VK_NV_cooperative_matrix2` et les formats de matrices FP16 et FP32 vérifiés au démarrage. Les autres cas conservent les réductions par sous-groupes.

## Poids résidents

Le graphe conserve les facteurs FP16 et les échelles entières des blocs GGUF au lieu de développer les seize coefficients en FP32 au chargement. Les multiplications retrouvent les mêmes facteurs FP32 dans les registres au moment de la projection. La taille des blocs en mémoire vidéo change sans modifier le GGUF sur disque.

| Format | Octets du GGUF par bloc de 256 | Graphe 0.4 | Graphes 0.5 et 0.6 | Réduction du bloc résident |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 144 | 192 | 160 | 16,7 % |
| Q5_K | 176 | 224 | 192 | 14,3 % |
| Q6_K | 210 | 256 | 224 | 12,5 % |

Le [pilote du graphe](../blood/gpu_graph.blood) calcule les allocations à partir du format. Les variantes spécialisées emploient des dispositions différentes de celles de la version 0.5. Les entrées CUDA `graph_v3_*` et les fichiers Vulkan `v3-*.spv` évitent de mélanger les deux générations. Mets à jour les exécutables, `colibri-cuda.fatbin` et le répertoire `colibri-vulkan/` ensemble.

## Compilation

Depuis la racine du dépôt sous Linux, utilise `./build-blood.sh llama cuda vulkan`. Pour compiler seulement les programmes GPU, utilise `make -C blood/gpu cuda vulkan`. La cible CUDA par défaut est `sm_75`. Tu peux la modifier avec `CUDA_ARCH`. La compilation Vulkan nécessite un `glslc` compatible avec les extensions de matrices coopératives NVIDIA et la cible `vulkan1.3` pour le programme 72. La construction vérifie les sources du paquet avec Blood 0.0.26 avant de construire `kernelc`.

Le compilateur Blood standard ne fournit pas de cible GPU prête à l’emploi pour ces kernels. Ce dépôt fournit un [générateur spécialisé](main.blood) et [l’adaptation aux deux cibles](target.blood). Le générateur parcourt les fonctions Blood et spécialise les points d’entrée. Il traduit les [opérations de groupe et de matrice](ops.blood) en instructions des deux cibles, y compris le PTX intégré pour CUDA et les [opérations SPIR-V](spirv.blood) pour Vulkan. Le code intermédiaire utilise la syntaxe CUDA C++ ou GLSL. Il est produit dans `blood/gpu/.build/`. Les compilateurs `nvcc` et `glslc` produisent respectivement le fatbinary et les modules SPIR-V. L’inférence charge ces fichiers depuis le dossier de l’exécutable sans compiler de code à la volée.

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

Les tests natifs exécutent notamment la même fonction SwiGLU que le générateur traduit. Les opérations synchronisées sont vérifiées sur les vrais pilotes. Après compilation depuis la racine, définis les chemins vers les trois GGUF Q4_K_M et exécute les contrôles suivants.

```sh
GPU_LIB_DIR="$PWD/dist-blood" GPU_SMOKE_LARGE=1 blood/tools/gpu-smoke.sh
python3 blood/tools/graph_smoke.py ./dist-blood/colibri-blood "$Q3" qwen3-0.6b-q4_k_m
python3 blood/tools/graph_smoke.py ./dist-blood/colibri-blood "$Q35" qwen3.5-0.8b-q4_k_m
python3 blood/tools/graph_smoke.py ./dist-blood/colibri-blood "$Q25" qwen2.5-1.5b-instruct-q4_k_m
```

[Résultats, audit des logits et comparaison avec llama.cpp et Blood 0.5](../blood/KERNEL-BENCHMARKS.md)
