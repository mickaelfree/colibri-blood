# Débit de Colibri Blood 0.2 face à Colibri C

Sur cet i9-9900K avec une RTX 2080 SUPER, Blood est plus rapide sur CPU pour OLMoE int8 avec les fichiers en cache. Pour Qwen3 et Qwen3.5 en GGUF, l’original décode beaucoup plus vite sur les trois moteurs. Le temps de lancement pèse davantage sur les réponses courtes.

[Mesures individuelles et identifiants générés](tools/measurements.csv) · [Programme de mesure](tools/benchmark.py) · [Version C de référence](https://github.com/JustVugg/colibri/tree/250de8cee0a18a2fb5c4fb6ce5cf5a0d8532b5ca)

## OLMoE-1B-7B-0125-Instruct, int8

Prompt de cinq tokens, douze tokens prédits. [Identifiants de référence de Colibri](../c/ref_olmoe_real.json).

| Moteur | Décodage (tokens/s) | Premier token (s) | Prompt et génération (s) | Processus entier (s) | Tokens identiques |
| --- | ---: | ---: | ---: | ---: | ---: |
| Colibri C · CPU | 5,12 | 0,709 | 2,857 | 3,445 | 12/12 |
| Blood · CPU | 7,65 | 0,598 | 2,038 | 2,409 | 12/12 |
| Blood · CUDA | 6,68 | 0,986 | 2,632 | 3,178 | 12/12 |
| Colibri C · Vulkan dense | 5,90 | 0,654 | 2,476 | 4,779 | 12/12 |
| Blood · Vulkan | 4,81 | 1,385 | 3,663 | 4,188 | 12/12 |
| Colibri C · Vulkan | 28,72 | 0,136 | 0,507 | 9,215 | 5/12 |

Le moteur C en CUDA demandait 7,18 Gio libres sur la carte et en trouvait 4,43. Son journal indique un retour au CPU. Aucune vitesse CUDA du C n’est donc annoncée pour ce modèle. Blood laisse les experts en RAM ou sur disque et transfère ceux qui sont sélectionnés.

Le mode Vulkan standard de l’original a changé de continuation au sixième token. La ligne « Vulkan dense » est une configuration distincte avec les projections denses sur carte et les experts sur CPU. Les réglages `COLI_VK_TIER=0` et `COLI_VK_CHAIN=0` rétablissent les douze tokens de référence sur cette machine. Blood utilise ses kernels Vulkan pour les projections et les experts. Ces placements différents influent sur les temps.

## Qwen3.5 0,8B, GGUF Q4_K_M

[Poids Unsloth](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0) · [Référence](tools/refs/qwen3.5-0.8b-q4_k_m.json)

| Moteur | Décodage (tokens/s) | Premier token (s) | Prompt et génération (s) | Processus entier (s) | Tokens identiques |
| --- | ---: | ---: | ---: | ---: | ---: |
| Colibri C · CPU | 14,17 | 0,071 | 1,154 | 1,962 | 16/16 |
| Blood · CPU | 6,84 | 0,563 | 2,642 | 2,707 | 16/16 |
| Colibri C · CUDA | 312,91 | 0,143 | 0,188 | 1,023 | 16/16 |
| Blood · CUDA | 38,36 | 0,348 | 0,736 | 1,013 | 16/16 |
| Colibri C · Vulkan | 227,83 | 0,023 | 0,088 | 1,832 | 16/16 |
| Blood · Vulkan | 12,69 | 0,544 | 1,743 | 1,989 | 16/16 |

## Qwen3 0,6B, GGUF Q4_K_M

[Poids Unsloth](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b) · [Référence](tools/refs/qwen3-0.6b-q4_k_m.json)

| Moteur | Décodage (tokens/s) | Premier token (s) | Prompt et génération (s) | Processus entier (s) | Tokens identiques |
| --- | ---: | ---: | ---: | ---: | ---: |
| Colibri C · CPU | 46,62 | 0,032 | 0,348 | 0,635 | 16/16 |
| Blood · CPU | 17,40 | 0,215 | 1,054 | 1,085 | 16/16 |
| Colibri C · CUDA | 304,30 | 0,124 | 0,175 | 0,708 | 12/16 |
| Blood · CUDA | 115,38 | 0,129 | 0,259 | 0,457 | 16/16 |
| Colibri C · Vulkan | 239,85 | 0,036 | 0,099 | 1,291 | 16/16 |
| Blood · Vulkan | 33,04 | 0,273 | 0,729 | 0,921 | 16/16 |

La configuration CUDA de Colibri C sur Qwen3 a fait diverger la suite générée. Un taux d’accord sur un court prompt vérifie une exécution particulière. Il ne mesure pas la qualité du modèle.

## Conditions de mesure

- Linux x86-64, Intel Core i9-9900K, 8 cœurs et 16 threads matériels, 31 Gio de RAM utilisable, NVIDIA GeForce RTX 2080 SUPER de 8 Gio. Blood 0.0.26 et Clang 22. Le C utilise GCC avec les options optimisées du Makefile, OpenMP avec 8 threads. La machine exécutait aussi d’autres applications.
- Le programme lance les moteurs en série et inverse l’ordre au deuxième passage. Chaque case est la médiane de trois mesures, avec un nouveau processus à chaque fois. Le mode Vulkan standard d’OLMoE a été mesuré dans une série séparée. Les poids sont identiques entre C et Blood pour chaque modèle. `--warm` touche chaque page avant le chronomètre. Le système peut encore libérer des pages.
- La commande utilise les identifiants de « The capital of France is » et le décodage glouton. Le délai du premier token commence quand le moteur traite le prompt. La vitesse de décodage divise les 11 ou 15 tokens suivants par leur durée. La durée du processus inclut ouverture du modèle, initialisation du pilote, inférence et fermeture. Ces tests numériques excluent la construction du tokenizer et la mise en forme du dialogue.
- Pour OLMoE, le programme ajoute [trois lignes de chronométrage](tools/measure.patch) dans une copie de `olmoe.c`. Les fichiers C du dépôt restent intacts. Pour Qwen, il utilise les durées arrondies rapportées par `qwen36` sans modification. Les références Qwen ont été obtenues avec llama.cpp à température nulle sur CPU. Les options de calcul de l’original, dont la recherche de préfixes répétitifs, restent celles du moteur en mode référence.
- Le débit des petites générations varie avec les accès disque et la charge. Une requête texte OLMoE avec le lanceur local, après utilisation d’autres modèles, a attendu 23,3 s pour le premier token. Ce chiffre illustre un autre usage avec un prompt de dialogue et des pages à relire. Les médianes ci-dessus ne prédisent donc pas le premier démarrage après un redémarrage.
- Les modules GPU de Blood exécutent des projections séparées. La récurrence, le calcul d’attention, le routage et la sélection du token s’effectuent en Blood sur CPU. Les journaux du C montrent que son moteur Qwen conserve davantage d’opérations sur la carte. Les allers-retours entre CPU et GPU restent à optimiser dans Blood.

## Reproduire les mesures

Depuis la racine du fork sur Linux, indique les chemins des trois modèles. La compilation GPU suppose que les outils CUDA et Vulkan sont installés. Ajuste la cible CUDA à ta carte.

```sh
export OLMOE=/chemin/olmoe-int8
export Q35=/chemin/Qwen3.5-0.8B-Q4_K_M.gguf
export Q3=/chemin/Qwen3-0.6B-Q4_K_M.gguf
./build-blood.sh cuda vulkan
bench=$(mktemp -d)
mkdir "$bench/cpu" "$bench/gpu"
for dir in "$bench/cpu" "$bench/gpu"; do
  git archive HEAD:c | tar xf - -C "$dir"
  patch -d "$dir" -p1 < blood/tools/measure.patch
done
make -C "$bench/cpu" -j2 olmoe qwen36
make -C "$bench/gpu" -j2 olmoe qwen36 CUDA=1 CUDA_ARCH=sm_75 VK=1
python3 blood/tools/benchmark.py ./dist-blood/colibri-blood "$OLMOE" --warm \
  --cpu "$bench/cpu/olmoe" --gpu "$bench/gpu/olmoe" \
  --engines c-cpu cpu cuda vulkan c-vulkan-dense --logs "$bench/olmoe"
python3 blood/tools/benchmark.py ./dist-blood/colibri-blood "$Q35" --warm --qwen \
  --cpu "$bench/cpu/qwen36" --gpu "$bench/gpu/qwen36" \
  --ref blood/tools/refs/qwen3.5-0.8b-q4_k_m.json \
  --engines c-cpu cpu c-cuda cuda c-vulkan vulkan --logs "$bench/q35"
python3 blood/tools/benchmark.py ./dist-blood/colibri-blood "$Q3" --warm --qwen \
  --cpu "$bench/cpu/qwen36" --gpu "$bench/gpu/qwen36" \
  --ref blood/tools/refs/qwen3-0.6b-q4_k_m.json \
  --engines c-cpu cpu c-cuda cuda c-vulkan vulkan --logs "$bench/q3"
```

Pour isoler le mode Vulkan standard du C sur OLMoE, remplace la liste des moteurs de la première commande par `--engines c-vulkan`. Si une continuation diverge, le programme affiche les mesures puis renvoie un code d’erreur. Les journaux détaillés permettent de vérifier le moteur réellement actif.
