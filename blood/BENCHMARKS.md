# Qwen sur RTX 2080 SUPER · Colibri Blood 0.3 et Colibri C

Sur une question en français avec 128 tokens générés, le décodage de Blood gagne **20 à 25 % sur CUDA** et **59 à 63 % sur Vulkan**. Sur la suite numérique, les quatre moteurs reproduisent la référence complète. Le débit varie avec les répétitions que le moteur peut proposer puis vérifier en parallèle.

[96 mesures et identifiants générés](tools/qwen-0.3.csv) · [Programme de mesure](tools/benchmark.py) · [Références](tools/refs) · [Historique 0.2 avec CPU et OLMoE](BENCHMARKS-0.2.md)

## Lire les résultats

- La médiane porte sur trois lancements par case, en alternant l’ordre des moteurs. Les fichiers sont relus avant chaque passage. Le processus démarre à neuf pour chaque mesure sur la même machine, également utilisée par le bureau.
- Le débit exclut le premier token. Le temps du premier token commence au traitement du prompt. Le processus entier inclut le chargement, la préparation des poids du graphe, la génération et la fermeture. Pour le C, le script estime le débit à partir de la vitesse totale et du délai du premier token arrondis par le programme. Blood mesure directement le temps de décodage avec une horloge en nanosecondes.
- L’accord compte les identifiants identiques à la même position dans la continuation de référence de llama.cpp sur CPU. Une divergence précoce peut modifier toute la suite. Cette colonne ne mesure pas la qualité du texte. Les essais de dialogue et d’Apollo 11 comparent des générations de même longueur dont le contenu peut différer.
- Les deux pilotes Blood ont donné les mêmes identifiants sur chaque essai. Les tests comparent aussi le graphe unitaire au graphe par quatre sur les trois prompts longs. Aucun token n’est accepté sans validation par le modèle.

## Résultats

### Question en français

| Modèle | API | C en tok/s | Blood en tok/s | Gain | Premier token C / Blood (ms) | Processus C / Blood (ms) | Accord avec llama.cpp C / Blood |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0,6B | CUDA | 309,5 | **386,7** | 25 % | 164 / 17 | 1117 / 637 | 30/128 · 31/128 |
| Qwen3 0,6B | Vulkan | 227,1 | **370,5** | 63 % | 41 / 20 | 1723 / 710 | 68/128 · 31/128 |
| Qwen3.5 0,8B | CUDA | 319,5 | **383,7** | 20 % | 149 / 16 | 1215 / 692 | 37/128 · 71/128 |
| Qwen3.5 0,8B | Vulkan | 234,7 | **374,1** | 59 % | 21 / 19 | 1966 / 737 | 69/128 · 71/128 |

### Suite numérique

| Modèle | API | C en tok/s | Blood en tok/s | Gain | Premier token C / Blood (ms) | Processus C / Blood (ms) | Accord avec llama.cpp C / Blood |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0,6B | CUDA | 324,7 | **522,1** | 61 % | 217 / 12 | 1497 / 647 | 128/128 · 128/128 |
| Qwen3 0,6B | Vulkan | 243,8 | **475,9** | 95 % | 42 / 14 | 2053 / 680 | 128/128 · 128/128 |
| Qwen3.5 0,8B | CUDA | 363,7 | **498,7** | 37 % | 173 / 14 | 1376 / 689 | 128/128 · 128/128 |
| Qwen3.5 0,8B | Vulkan | 226,3 | **470,8** | 108 % | 23 / 15 | 2503 / 710 | 128/128 · 128/128 |

### Capitale

| Modèle | API | C en tok/s | Blood en tok/s | Gain | Premier token C / Blood (ms) | Processus C / Blood (ms) | Accord avec llama.cpp C / Blood |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0,6B | CUDA | 282,3 | **524,7** | 86 % | 164 / 4 | 862 / 363 | 12/16 · 16/16 |
| Qwen3 0,6B | Vulkan | 230,3 | **472,6** | 105 % | 36 / 5 | 1433 / 417 | 16/16 · 16/16 |
| Qwen3.5 0,8B | CUDA | 362,5 | **458,4** | 26 % | 142 / 5 | 877 / 434 | 16/16 · 16/16 |
| Qwen3.5 0,8B | Vulkan | 222,1 | **444,0** | 100 % | 23 / 5 | 1894 / 502 | 16/16 · 16/16 |

### Apollo 11

| Modèle | API | C en tok/s | Blood en tok/s | Gain | Premier token C / Blood (ms) | Processus C / Blood (ms) | Accord avec llama.cpp C / Blood |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0,6B | CUDA | 313,3 | **444,6** | 42 % | 166 / 9 | 1162 / 600 | 28/128 · 29/128 |
| Qwen3 0,6B | Vulkan | 231,4 | **428,1** | 85 % | 38 / 13 | 1796 / 687 | 28/128 · 29/128 |
| Qwen3.5 0,8B | CUDA | 606,3 | **874,0** | 44 % | 146 / 12 | 1100 / 539 | 12/128 · 12/128 |
| Qwen3.5 0,8B | Vulkan | 228,9 | **772,6** | 238 % | 24 / 13 | 2342 / 607 | 19/128 · 12/128 |

Le test Apollo 11 sur Qwen3.5 est un cas très répétitif. Les 128 tokens de Blood sont identiques à ceux du C CUDA et le moteur profite souvent de trois prédictions confirmées d’un coup. Les 874 tokens/s de ce test ne représentent pas un débit de dialogue habituel.

## Protocole

Linux x86-64, Intel Core i9-9900K, 31 Gio de RAM, NVIDIA GeForce RTX 2080 SUPER de 8 Gio, Blood 0.0.26 et Clang 22. Le [C de référence](https://github.com/JustVugg/colibri/tree/250de8cee0a18a2fb5c4fb6ce5cf5a0d8532b5ca) utilise son exécutable `qwen36` sans modification avec ses optimisations de décodage par défaut et huit threads OpenMP. Le script contrôle l’activité GPU des deux programmes. Les références sont des identifiants figés pour une génération gloutonne, sans arrêt anticipé sur EOS.

| Jeu | Prompt | Nouveaux tokens |
| --- | --- | ---: |
| `dialog` | « Explique simplement pourquoi le ciel est bleu et donne un exemple. » avec les marqueurs utilisateur et assistant Qwen | 128 |
| `series` | `1, 2, 3, 4, 5, 6,` | 128 |
| `short` | `The capital of France is` | 16 |
| `long` | `In 1969, the first astronaut to walk on the Moon was` | 128 |

| Poids GGUF Q4_K_M | SHA-256 |
| --- | --- |
| [Qwen3 0,6B](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b) | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| [Qwen3.5 0,8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0) | `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517` |

## Reproduire les mesures

À la racine du fork, définis les chemins vers les deux fichiers locaux et adapte `CUDA_ARCH` à la carte. Pour chaque lancement, `benchmark.py` affiche les médianes et retourne un code non nul en cas de divergence avec la référence. Les commandes ci-dessous sont indépendantes.

```sh
export Q3=/chemin/Qwen3-0.6B-Q4_K_M.gguf
export Q35=/chemin/Qwen3.5-0.8B-Q4_K_M.gguf
./build-blood.sh cuda vulkan
bench=$(mktemp -d)
git archive HEAD:c | tar xf - -C "$bench"
make -C "$bench" -j2 qwen36 CUDA=1 CUDA_ARCH=sm_75 VK=1
python3 blood/tools/benchmark.py ./dist-blood/colibri-blood "$Q3" --qwen --warm --graph on \
  --gpu "$bench/qwen36" --engines c-cuda cuda c-vulkan vulkan \
  --ref blood/tools/refs/qwen3-0.6b-q4_k_m-dialog.json --logs "$bench/dialog-q3"
python3 blood/tools/benchmark.py ./dist-blood/colibri-blood "$Q35" --qwen --warm --graph on \
  --gpu "$bench/qwen36" --engines c-cuda cuda c-vulkan vulkan \
  --ref blood/tools/refs/qwen3.5-0.8b-q4_k_m-dialog.json --logs "$bench/dialog-q35"
```

Remplace le suffixe `-dialog` par `-series`, `-long` ou supprime le suffixe pour la référence courte. Les tests de [non-régression](tools/graph_smoke.py) vérifient en plus les sorties du mode classique, le respect du budget mémoire et l’égalité des sorties avec et sans regroupement.
