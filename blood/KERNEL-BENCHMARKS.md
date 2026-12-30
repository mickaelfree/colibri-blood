# Kernels Blood 0.5 face à llama.cpp et Blood 0.4

Sur les trois GGUF Qwen Q4_K_M testés sur RTX 2080 SUPER, Blood 0.5 conserve **18 sorties sur 18** de [Blood 0.4](https://github.com/mickaelfree/colibri-blood/tree/c3b44224bc20a7062c843d8a71ed35d9dd7f27be). Face au serveur officiel de [llama.cpp b13810](https://github.com/ggml-org/llama.cpp/releases/tag/b13810) sur le même pilote, la correspondance est intégrale dans **14 cas sur 18**. Les trois dialogues CUDA et l’amorce anglaise Qwen2.5 Vulkan divergent. Dans ces quatre cas, les deux pilotes de llama.cpp diffèrent aussi entre eux. Blood rend la même séquence sur les deux pilotes et suit l’une des deux références. Ce constat est limité aux entrées testées.

Les tableaux donnent les médianes de six essais à chaud. Les débits sont en tokens par seconde. Les deux colonnes de durée donnent **llama.cpp / Blood 0.5** en millisecondes. Le préfixe compte les tokens de sortie identiques à llama.cpp avant la première différence. Un préfixe de 128 signifie que les 128 identifiants sont identiques. Une ligne avec une divergence compare deux textes différents de même longueur.

## Dialogue en français

« Explique simplement pourquoi le ciel est bleu et donne un exemple. » au format de conversation Qwen. Le prompt compte 21 tokens pour Qwen3.5 et 23 pour les deux autres.

| Qwen | Pilote | llama.cpp | Blood 0.4 | Blood 0.5 | vs 0.4 | vs llama.cpp | Premier token | Requête | Préfixe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.5 1,5B | CUDA | 222,6 | 222,5 | 244,7 | +10,0 % | +9,9 % | 9,3 / 30,4 | 581,3 / 551,7 | 105/128 |
| 2.5 1,5B | Vulkan | 205,7 | 212,6 | 224,9 | +5,8 % | +9,3 % | 14,7 / 36,1 | 632,2 / 600,7 | 128/128 |
| 3 0,6B | CUDA | 364,7 | 395,2 | 411,7 | +4,2 % | +12,9 % | 6,1 / 15,1 | 360,0 / 324,4 | 26/128 |
| 3 0,6B | Vulkan | 267,4 | 361,3 | 391,6 | +8,4 % | +46,4 % | 9,7 / 19,0 | 488,8 / 346,5 | 128/128 |
| 3.5 0,8B | CUDA | 266,0 | 337,2 | 368,4 | +9,2 % | +38,5 % | 19,7 / 16,3 | 496,9 / 364,6 | 30/128 |
| 3.5 0,8B | Vulkan | 217,9 | 384,1 | 402,8 | +4,9 % | +84,9 % | 34,6 / 18,8 | 630,2 / 337,6 | 128/128 |

L’évolution du débit par rapport à Blood 0.4 va de +4,2 % à +10,0 % pour cette entrée.

Pour ce dialogue, les intervalles ci-dessous vont de l’essai le plus lent à l’essai le plus rapide en tokens par seconde. Ils donnent une idée des fluctuations d’une exécution à l’autre.

| Qwen | Pilote | llama.cpp | Blood 0.4 | Blood 0.5 |
| --- | --- | ---: | ---: | ---: |
| 2.5 1,5B | CUDA | 206–233 | 194–233 | 224–248 |
| 2.5 1,5B | Vulkan | 198–213 | 210–220 | 219–234 |
| 3 0,6B | CUDA | 330–379 | 369–404 | 402–419 |
| 3 0,6B | Vulkan | 232–300 | 352–363 | 382–395 |
| 3.5 0,8B | CUDA | 218–284 | 179–361 | 332–412 |
| 3.5 0,8B | Vulkan | 186–221 | 379–389 | 228–406 |

## Amorce en anglais

« In 1969, the first astronaut to walk on the Moon was » compte 16 tokens. Certaines suites générées se répètent. Le nom interne `long` désigne la continuation. Toutes les entrées de ce test sont courtes.

| Qwen | Pilote | llama.cpp | Blood 0.4 | Blood 0.5 | vs 0.4 | vs llama.cpp | Premier token | Requête | Préfixe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.5 1,5B | CUDA | 218,9 | 329,4 | 347,1 | +5,4 % | +58,6 % | 9,0 / 20,9 | 592,4 / 390,0 | 128/128 |
| 2.5 1,5B | Vulkan | 205,5 | 306,5 | 305,8 | -0,2 % | +48,8 % | 13,1 / 24,3 | 633,5 / 440,4 | 42/128 |
| 3 0,6B | CUDA | 371,2 | 461,5 | 469,7 | +1,8 % | +26,5 % | 5,6 / 10,2 | 351,8 / 281,4 | 128/128 |
| 3 0,6B | Vulkan | 263,2 | 430,2 | 442,2 | +2,8 % | +68,0 % | 11,0 / 12,6 | 496,2 / 303,6 | 128/128 |
| 3.5 0,8B | CUDA | 266,8 | 893,1 | 895,2 | +0,2 % | +235,5 % | 18,4 / 12,5 | 494,0 / 157,1 | 128/128 |
| 3.5 0,8B | Vulkan | 209,8 | 805,8 | 813,3 | +0,9 % | +287,6 % | 33,9 / 13,8 | 645,5 / 174,7 | 128/128 |

L’évolution du débit par rapport à Blood 0.4 va de -0,2 % à +5,4 % pour cette entrée.

## Suite numérique

« 1, 2, 3, 4, 5, 6, » compte 17 tokens. Les chiffres changent et les séparateurs reviennent à intervalles réguliers. Ce cas favorise la prédiction de motifs.

| Qwen | Pilote | llama.cpp | Blood 0.4 | Blood 0.5 | vs 0.4 | vs llama.cpp | Premier token | Requête | Préfixe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.5 1,5B | CUDA | 224,7 | 302,6 | 559,5 | +84,9 % | +149,0 % | 9,4 / 23,4 | 577,1 / 252,5 | 128/128 |
| 2.5 1,5B | Vulkan | 207,0 | 282,1 | 468,6 | +66,1 % | +126,4 % | 15,0 / 28,1 | 630,1 / 299,7 | 128/128 |
| 3 0,6B | CUDA | 360,1 | 558,5 | 1028,6 | +84,2 % | +185,6 % | 6,1 / 11,4 | 363,8 / 135,5 | 128/128 |
| 3 0,6B | Vulkan | 250,5 | 498,0 | 858,6 | +72,4 % | +242,7 % | 10,1 / 14,3 | 527,0 / 168,0 | 128/128 |
| 3.5 0,8B | CUDA | 180,9 | 477,5 | 865,3 | +81,2 % | +378,3 % | 29,5 / 14,2 | 747,2 / 165,4 | 128/128 |
| 3.5 0,8B | Vulkan | 209,4 | 477,5 | 795,9 | +66,7 % | +280,1 % | 35,2 / 15,4 | 642,2 / 179,0 | 128/128 |

L’évolution du débit par rapport à Blood 0.4 va de +66,1 % à +84,9 % pour cette entrée.

## Premiers écarts

La position commence à 1 après le prompt. Les mots sont les fragments obtenus par `--detokenize` avec le GGUF de chaque ligne. Les espaces initiaux sont omis.

| Modèle | Pilote | Entrée | Position | llama.cpp | Blood 0.5 |
| --- | --- | --- | ---: | --- | --- |
| Qwen3 | CUDA | Dialogue | 27 | 21321 · physics | 2874 · reason |
| Qwen3.5 | CUDA | Dialogue | 31 | 3847 · comment | 501 · le |
| Qwen2.5 | CUDA | Dialogue | 106 | 662 · en | 41744 · pendant |
| Qwen2.5 | Vulkan | Amorce anglaise | 43 | 11108 · Thomas | 7937 · Michael |

## Calcul et vérification

- Les [kernels](../blood-gpu/README.md) sont écrits et vérifiés en Blood. Un générateur spécialisé émet du CUDA C++ et du GLSL pour `nvcc` et `glslc`. La réduction du maximum utilise quatre sous-groupes et une barrière par bloc. En cas d’égalité, le plus petit identifiant gagne.
- Le [format des poids résidents](../blood-gpu/README.md#poids-résidents) économise 32 octets par bloc de 256 poids Q4_K, Q5_K ou Q6_K. Les échelles se reconstruisent à partir des facteurs GGUF pendant la projection. Le fichier sur disque ne change pas.
- Le [traitement du prompt](main.blood) regroupe les deux ou trois dernières positions quand il reste assez de place. Le masque causal rend les positions de remplissage invisibles aux positions utiles. Seules les positions réelles avancent le contexte.
- La [recherche de motifs](lookup.blood) examine trois répétitions, y compris les suites dont certains champs varient. Chaque proposition est vérifiée par le modèle. Le moteur conserve uniquement le préfixe confirmé. Aucun token rejeté ne compte dans le débit. `--batch 1` désactive le regroupement et les propositions.
- Les différences de calcul peuvent modifier le choix glouton puis toute la suite. Ces mesures n’établissent ni une équivalence numérique générale ni la qualité du texte. Les gains mesurés sur une suite répétitive ne représentent pas ceux d’un dialogue.

## Protocole

Linux x86-64, i9-9900K, RTX 2080 SUPER 8 Gio, pilote NVIDIA 620.85.02, Blood 0.0.26, Clang 22 et CUDA 13.5 avec cible `sm_75`. Les [sources et empreintes des trois modèles et des deux serveurs officiels](LLAMA-BENCHMARKS.md#données-et-reproduction) sont les mêmes que pour le test précédent. La version 0.4 est remesurée ici. Le bureau reste actif. Les horloges et la charge varient, ce qui limite l’interprétation des petits écarts.

Un seul serveur de test occupe le GPU à la fois. Pour chaque couple modèle et pilote, le premier bloc enchaîne llama.cpp, Blood 0.4 et Blood 0.5. Le second inverse à la fois cet ordre et celui des prompts. Chaque bloc comporte une chauffe exclue puis trois essais par entrée et moteur. Le chargement est exclu. Les journaux du serveur sont contrôlés pour confirmer que toutes les couches de llama.cpp sont déportées, et que le graphe résident de Blood est actif.

Les serveurs utilisent un contexte de 4 096 et les mêmes [identifiants d’entrée](tools/refs). llama.cpp reçoit `-np 1 -t 8 -ngl all --no-cache-prompt` et `--device CUDA0` ou `--device Vulkan0`. Blood reçoit `--graph on --batch 4`. Les appels locaux à `/completion` imposent `temperature=0`, `top_k=1`, `cache_prompt=false`, `ignore_eos=true`, `return_tokens=true`, `stream=false` et `n_predict=128`. Chaque requête repart d’un contexte vide. La première prédiction est comptée dans `prompt_ms`, hors tokenisation. Le débit vaut `127000 / predicted_ms`. La durée de la requête est mesurée par le client local jusqu’à la lecture de la réponse HTTP.

## Reproduire les mesures

[324 mesures brutes](tools/kernel-0.5.csv) · [Tokens par empreinte SHA-256](tools/kernel-0.5.tokens.json) · [Comparateur](tools/kernel_benchmark.py) · [Vérification](tools/kernel_replay.py)

Depuis la racine du dépôt, la première commande contrôle les empreintes des sorties, les préfixes et les débits sans GPU. La deuxième rejoue les dix-huit cas avec les GGUF locaux et les références enregistrées. L’option `--require-match` renvoie le code 1 si au moins un token diffère de llama.cpp. Sur les résultats joints, ce contrôle strict échoue dans les quatre cas signalés.

```sh
python3 blood/tools/kernel_replay.py
python3 blood/tools/kernel_replay.py --blood ./dist-blood/llama-blood \
  --q3 "$Q3" --q35 "$Q35" --q25 "$Q25" --require-match
```

Pour refaire les mesures, définis les chemins vers les deux binaires `llama-server`, l’exécutable `llama-blood` 0.4 avec ses propres programmes GPU et les trois modèles. Le comparateur écrit aussi une référence JSON pour chaque combinaison.

```sh
python3 blood/tools/kernel_benchmark.py --previous "$BLOOD04" --blood ./dist-blood/llama-blood \
  --q3 "$Q3" --q35 "$Q35" --q25 "$Q25" --cuda "$LLAMA_CUDA" --vulkan "$LLAMA_VULKAN" \
  --logs /tmp/kernel-ref --output /tmp/kernel-0.5.csv
./dist-blood/llama-blood -m "$Q3" --backend cuda --graph on \
  --verify /tmp/kernel-ref/qwen3-0.6b-q4_k_m-cuda-series.json
```
