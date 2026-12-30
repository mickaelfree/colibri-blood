# Qwen avec Blood 0.6 et llama.cpp sur RTX 2080 SUPER

Sur les trois GGUF Q4_K_M testés, **les 18 générations de 128 tokens reproduisent exactement celles de llama.cpp**. Les deux modes Blood donnent ce résultat, avec et sans anticipation. L’audit séparé confirme aussi l’égalité bit à bit des 424 083 456 scores de sortie en FP32 par mode.

En mode par défaut, le débit médian de décodage progresse de **+5,5 % à +33,9 %** par rapport à Blood 0.5 selon le cas. La médiane des 18 gains atteint +17,6 %. Face à llama.cpp, les gains vont de +18,7 % à +264,1 % avec une médiane de +76,4 %. Les entrées répétitives favorisent l’anticipation. Ces chiffres concernent le décodage à chaud sur une seule machine.

## Les quatre écarts corrigés

La [version 0.5](https://github.com/mickaelfree/colibri-blood/blob/b1b8dc3195a0a69005a119655ad24ba4e73c6d15/blood/KERNEL-BENCHMARKS.md) reproduisait 14 des 18 réponses. Les positions ci-dessous commencent à 1 et excluent le prompt. Chaque identifiant correspond au premier token qui divergeait.

| Modèle | Pilote | Entrée | Position | ID en 0.5 | ID en 0.6 et llama.cpp | Suite identique en 0.6 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen3 0,6B | CUDA | Dialogue | 27 | `2874` | `21321` | 128/128 |
| Qwen3.5 0,8B | CUDA | Dialogue | 31 | `501` | `3847` | 128/128 |
| Qwen2.5 1,5B | CUDA | Dialogue | 106 | `41744` | `662` | 128/128 |
| Qwen2.5 1,5B | Vulkan | Lune | 43 | `7937` | `11108` | 128/128 |

Dans ces quatre cas, les deux serveurs officiels CUDA et Vulkan divergent eux-mêmes. La comparaison associe donc toujours chaque exécution à la référence **du même pilote**. Les [tests des archives](tools/test_kernel_audit.py) vérifient que les prompts et les sorties officielles sont identiques à ceux de la [série 0.5](tools/kernel-0.5.csv).

Les [kernels Blood](../blood-gpu/README.md) et les plans [CUDA](tensor_schedule.blood) et [Vulkan](vk_schedule.blood) tiennent compte de la quantification des activations, de l’ordre des réductions et des arrondis intermédiaires. Le moteur adapte le découpage de l’attention à la longueur du cache et celui des blocs récurrents de Qwen3.5 aux positions de sauvegarde. La [vérification des suites anticipées](lookup.blood) respecte les changements de découpage en cours de génération. Le moteur n’utilise aucun des fichiers de référence pendant l’inférence.

## Débit de décodage en tokens par seconde

Les colonnes indiquent les médianes de 10 mesures par moteur et par cas. Les pourcentages utilisent les valeurs avant arrondi.

- **Dialogue** reprend la demande « Explique simplement pourquoi le ciel est bleu et donne un exemple. » dans un gabarit ChatML fixe, avec un tour utilisateur et le début du tour assistant. Ce cas conserve les identifiants de la version 0.5, sans ajout du message système par défaut ni de la balise de raisonnement de Qwen3.5.
- **Lune** complète « In 1969, the first astronaut to walk on the Moon was ». Le nom historique de ce prompt court dans les CSV est `long`.
- **Suite** complète « 1, 2, 3, 4, 5, 6, ». Les 128 tokens produits ne comportent que 12 identifiants distincts sur les trois modèles.

La suite et certaines réponses à « Lune » contiennent beaucoup de répétitions. Sur Qwen3.5, la réponse à « Lune » comporte 20 identifiants distincts sur 128 tokens. Ces cas favorisent l’anticipation. Le dialogue et le contrôle unitaire donnent de meilleurs repères pour un texte peu répétitif.

### Mode par défaut avec anticipation

Blood peut vérifier jusqu’à quatre positions ensemble quand une suite se répète dans le contexte. Seuls les tokens acceptés comptent. Il n’y a aucun modèle auxiliaire. llama.cpp conserve son décodage standard.

| Modèle | Pilote | Entrée | llama.cpp | Blood 0.5 | Blood 0.6 | Gain sur 0.5 | Gain sur llama.cpp |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1,5B | CUDA | Dialogue | 247,0 | 250,4 | **293,3** | +17,1 % | +18,7 % |
| Qwen3 0,6B | CUDA | Dialogue | 369,6 | 390,9 | **455,4** | +16,5 % | +23,2 % |
| Qwen3.5 0,8B | CUDA | Dialogue | 306,0 | 403,8 | **434,6** | +7,6 % | +42,0 % |
| Qwen2.5 1,5B | Vulkan | Dialogue | 217,2 | 236,2 | **286,4** | +21,3 % | +31,8 % |
| Qwen3 0,6B | Vulkan | Dialogue | 314,4 | 388,5 | **494,3** | +27,2 % | +57,2 % |
| Qwen3.5 0,8B | Vulkan | Dialogue | 251,1 | 401,1 | **423,1** | +5,5 % | +68,5 % |
| Qwen2.5 1,5B | CUDA | Lune | 245,6 | 353,3 | **441,1** | +24,9 % | +79,6 % |
| Qwen3 0,6B | CUDA | Lune | 351,3 | 456,4 | **538,9** | +18,1 % | +53,4 % |
| Qwen3.5 0,8B | CUDA | Lune | 310,1 | 884,0 | **1 126,2** | +27,4 % | +263,1 % |
| Qwen2.5 1,5B | Vulkan | Lune | 214,3 | 327,7 | **366,0** | +11,7 % | +70,8 % |
| Qwen3 0,6B | Vulkan | Lune | 311,3 | 439,8 | **539,0** | +22,5 % | +73,1 % |
| Qwen3.5 0,8B | Vulkan | Lune | 247,4 | 790,8 | **839,8** | +6,2 % | +239,5 % |
| Qwen2.5 1,5B | CUDA | Suite | 235,4 | 574,1 | **768,9** | +33,9 % | +226,7 % |
| Qwen3 0,6B | CUDA | Suite | 356,0 | 986,4 | **1 229,3** | +24,6 % | +245,3 % |
| Qwen3.5 0,8B | CUDA | Suite | 308,9 | 933,2 | **1 124,7** | +20,5 % | +264,1 % |
| Qwen2.5 1,5B | Vulkan | Suite | 216,7 | 501,2 | **569,2** | +13,6 % | +162,7 % |
| Qwen3 0,6B | Vulkan | Suite | 313,6 | 854,0 | **974,5** | +14,1 % | +210,7 % |
| Qwen3.5 0,8B | Vulkan | Suite | 247,4 | 795,5 | **839,3** | +5,5 % | +239,2 % |

### Un token à la fois

Le réglage `--batch 1` désactive l’anticipation au décodage. La préparation du prompt conserve ses produits matriciels par blocs. Le gain médian des 18 cas est de +15,3 % sur la version 0.5 et de +34,6 % sur llama.cpp. Les gains minimaux atteignent respectivement +5,9 % et +17,5 %.

| Modèle | Pilote | Entrée | llama.cpp | Blood 0.5 | Blood 0.6 | Gain sur 0.5 | Gain sur llama.cpp |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1,5B | CUDA | Dialogue | 229,2 | 234,2 | **270,8** | +15,6 % | +18,2 % |
| Qwen3 0,6B | CUDA | Dialogue | 384,0 | 416,1 | **494,1** | +18,7 % | +28,7 % |
| Qwen3.5 0,8B | CUDA | Dialogue | 326,4 | 402,1 | **446,5** | +11,1 % | +36,8 % |
| Qwen2.5 1,5B | Vulkan | Dialogue | 212,6 | 224,7 | **277,7** | +23,6 % | +30,6 % |
| Qwen3 0,6B | Vulkan | Dialogue | 321,7 | 407,6 | **517,2** | +26,9 % | +60,7 % |
| Qwen3.5 0,8B | Vulkan | Dialogue | 243,1 | 392,7 | **425,2** | +8,3 % | +74,9 % |
| Qwen2.5 1,5B | CUDA | Lune | 230,5 | 235,7 | **271,0** | +15,0 % | +17,5 % |
| Qwen3 0,6B | CUDA | Lune | 371,4 | 434,1 | **501,0** | +15,4 % | +34,9 % |
| Qwen3.5 0,8B | CUDA | Lune | 319,6 | 405,0 | **448,4** | +10,7 % | +40,3 % |
| Qwen2.5 1,5B | Vulkan | Lune | 213,7 | 229,2 | **277,0** | +20,9 % | +29,7 % |
| Qwen3 0,6B | Vulkan | Lune | 304,1 | 416,1 | **511,5** | +22,9 % | +68,2 % |
| Qwen3.5 0,8B | Vulkan | Lune | 254,7 | 394,5 | **421,2** | +6,8 % | +65,4 % |
| Qwen2.5 1,5B | CUDA | Suite | 232,1 | 238,4 | **274,7** | +15,2 % | +18,3 % |
| Qwen3 0,6B | CUDA | Suite | 385,6 | 433,4 | **498,7** | +15,1 % | +29,3 % |
| Qwen3.5 0,8B | CUDA | Suite | 333,6 | 405,6 | **448,2** | +10,5 % | +34,3 % |
| Qwen2.5 1,5B | Vulkan | Suite | 209,9 | 227,6 | **273,8** | +20,3 % | +30,4 % |
| Qwen3 0,6B | Vulkan | Suite | 323,8 | 415,1 | **515,9** | +24,3 % | +59,3 % |
| Qwen3.5 0,8B | Vulkan | Suite | 245,5 | 397,1 | **420,4** | +5,9 % | +71,3 % |

Les deux tableaux proviennent de séries distinctes. Les performances de llama.cpp changent aussi entre les deux séries. Pour comparer les moteurs, utilise les valeurs d’une même ligne. Sur une entrée peu répétitive, l’anticipation peut coûter plus cher que les tokens qu’elle économise.

## Latence sur le dialogue

Chaque cellule donne les médianes dans l’ordre **llama.cpp / Blood 0.5 / Blood 0.6** avec les réglages par défaut. La première durée est le `prompt_ms` interne, sur une entrée déjà tokenisée. La deuxième va de l’envoi de la requête HTTP à la lecture intégrale du JSON, sans streaming. Sur les trois entrées réunies, Blood 0.6 termine la requête entière plus vite que les deux autres moteurs dans 18 cas sur 18.

| Modèle | Pilote | Premier token (ms) | Requête entière (ms) |
| --- | --- | ---: | ---: |
| Qwen2.5 1,5B | CUDA | 8,2 / 29,7 / 8,2 | 523,4 / 539,3 / 442,2 |
| Qwen3 0,6B | CUDA | 5,9 / 15,6 / 4,2 | 351,8 / 341,5 / 283,6 |
| Qwen3.5 0,8B | CUDA | 16,5 / 16,3 / 8,1 | 432,9 / 333,8 / 300,9 |
| Qwen2.5 1,5B | Vulkan | 13,2 / 34,5 / 14,0 | 602,8 / 575,6 / 460,6 |
| Qwen3 0,6B | Vulkan | 8,0 / 18,9 / 6,6 | 413,0 / 346,5 / 264,6 |
| Qwen3.5 0,8B | Vulkan | 25,4 / 19,0 / 11,5 | 533,8 / 338,8 / 312,5 |

Sur les 18 entrées, Blood 0.6 calcule le premier token plus vite que Blood 0.5 dans les 18 cas et plus vite que llama.cpp dans 15 cas. Les trois exceptions concernent Qwen2.5. Le délai supplémentaire atteint 0,02 ms pour « Lune » sur CUDA, 0,82 ms pour le dialogue et 0,57 ms pour la suite sur Vulkan. Ces trois entrées courtes ne prédisent pas la vitesse de traitement d’un long prompt. Lors d’essais séparés de 4 064 tokens avec Qwen3 et Qwen2.5, llama.cpp a calculé le premier token plus vite que Blood sur les deux pilotes.

## Protocole

- Linux x86-64, Core i9-9900K, RTX 2080 SUPER 8 Gio, pilote NVIDIA 620.85.02, Blood 0.0.26, Clang 22.1.8, glslc 2026.4 et CUDA 13.5.37 avec cible `sm_75`. Le bureau reste actif. Les fréquences et la charge peuvent varier. Deux compilations de contrôle avec `nvcc -O3 -use_fast_math` et les compilateurs hôtes GCC 15.3 et 16.2.1 ont produit le même fichier CUDA, octet pour octet.
- Les deux versions officielles de [llama.cpp b13810](https://github.com/ggml-org/llama.cpp/releases/tag/b13810) correspondent à la [révision 2bbde6cd1](https://github.com/ggml-org/llama.cpp/tree/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d). Les [sources et empreintes des trois modèles et des deux distributions](LLAMA-BENCHMARKS.md#données-et-reproduction) restent celles du protocole initial. Le témoin Blood est la [révision b1b8dc3](https://github.com/mickaelfree/colibri-blood/tree/b1b8dc3195a0a69005a119655ad24ba4e73c6d15).
- Un seul serveur occupe le GPU à la fois. Pour chaque paire modèle/pilote, le premier bloc enchaîne llama.cpp, Blood 0.5 et Blood 0.6. Le deuxième inverse l’ordre des moteurs et des entrées. Chaque bloc exclut une chauffe par entrée et conserve 5 répétitions. Chaque série contient donc 540 mesures.
- `llama-server` utilise `-np 1 -t 8 -ngl all --no-cache-prompt` et `CUDA0` ou `Vulkan0`. Le [pilote du test](tools/llama_benchmark.py) vérifie que toutes les couches sont sur le GPU et que Blood utilise le graphe résident avec `--graph on`. Chaque requête repart d’un contexte vide de capacité 4 096 avec exactement les [mêmes identifiants d’entrée](tools/refs).
- `POST /completion` fixe `temperature=0`, `top_k=1`, `cache_prompt=false`, `ignore_eos=true`, `n_predict=128`, `return_tokens=true` et `stream=false`. Le lanceur refuse une réutilisation de cache, une longueur inattendue ou une sortie instable, y compris pendant la chauffe.
- Le premier token vient du traitement du prompt. Le débit suit le [calcul de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/tools/server/server-common.h#L519-L540), soit `127000 / predicted_ms`. Le contrôle de vitesse exige que la médiane de Blood 0.6 atteigne ou dépasse chacune des deux autres dans chaque cas. Cette condition porte sur le décodage, sans marge de tolérance. Elle ne s’applique ni au chargement à froid ni au délai du premier token.

## Du texte aux tokens

Le [test multilingue](tools/qwen_text.py) envoie du texte brut à chaque serveur. Il compare le résultat de `/tokenize` sur des accents décomposés, du hangul, des signes combinants, des caractères de contrôle et des séquences générées avec une graine fixe. Il compare aussi les 64 tokens produits par `/completion` à partir de neuf textes. Le serveur Blood exécute les deux modes. Ces vérifications sont séparées des 18 cas chronométrés, qui partent tous d’identifiants de tokens.

Le [test de chat](tools/qwen_chat.py) compare séparément les points d’entrée de llama.cpp et de Blood, avec les gabarits propres à chaque modèle. Chacun des deux modes réussit **450 contrôles sur 450**. Pour chacun des six couples modèle et moteur, il vérifie 39 rendus de gabarit et leurs tokens, 12 allers-retours avec des marqueurs spéciaux, 12 réponses de chat avec décompte et motif d’arrêt, et les 12 générations brutes correspondantes.

## Vérification de tous les logits

Le [contrôle des scores](tools/kernel_scores.py) compile deux programmes Blood distincts hors chronométrage. La [sonde de référence](tools/reference/main.blood.in) charge les bibliothèques authentifiées de la distribution officielle. La [sonde du moteur](tools/kernel-scores.blood.in) lit la ligne des scores avant chaque choix. Les deux génèrent librement à partir du prompt. Le vérificateur compare leurs identifiants au serveur officiel et leurs empreintes SHA-256 calculées sur tous les octets FP32, dans l’ordre des positions puis du vocabulaire. Il conserve les empreintes, les dimensions et les identifiants. Le moteur distribué fonctionne indépendamment de libllama et de GGML.

Un second corpus de [600 générations hors chronométrage](tools/kernel_contexts.py) couvre 93 longueurs d’entrée entre 1 et 4 064 tokens, six textes avec 128 tokens générés et une demande courte avec 16 tokens, pour chaque modèle et chaque pilote. Les longueurs contrôlées emploient des préfixes d’un passage répété, suivis de 32 tokens générés. Elles couvrent notamment les seuils de 256, 512 et 2 048 positions ainsi que la fin du contexte. Les deux modes ont reproduit les 22 560 tokens et les 4 152 483 840 scores par mode. Pour 61 des 300 combinaisons de modèle et d’entrée, les deux pilotes de référence produisent des suites différentes.

Les 47 variantes CUDA ont été compilées et leurs symboles vérifiés pour les 13 cibles de ce compilateur (`sm_75`, `sm_80`, `sm_86`, `sm_87`, `sm_88`, `sm_89`, `sm_90`, `sm_100`, `sm_110`, `sm_103`, `sm_120`, `sm_121`, `sm_107`). Seule la cible `sm_75` a été exécutée. Les 79 modules SPIR-V ont passé `spirv-val`. Les contrôles CUDA de mémoire et d’initialisation et les couches de validation Vulkan ont été utilisés sur des requêtes distinctes du chronométrage.

Ces observations concernent ces fichiers, cette carte, cette version des pilotes et ce décodage glouton à longueur imposée. Elles ne garantissent pas la parité sur d’autres GPU, les autres quantifications, le chemin général, le CPU ou un tirage aléatoire. Le projet couvre une partie des fonctionnalités de [llama.cpp](LLAMA.md#couverture-et-limites).

## Données et reproduction

| Contrôle | Mesures | Identifiants | Empreintes des scores |
| --- | --- | --- | --- |
| Mode par défaut | [CSV](tools/kernel-0.6.csv) | [JSON](tools/kernel-0.6.tokens.json) | [CSV commun aux deux modes](tools/kernel-0.6.scores.csv) |
| Un token à la fois | [CSV](tools/kernel-0.6-single.csv) | [JSON](tools/kernel-0.6-single.tokens.json) | [CSV commun aux deux modes](tools/kernel-0.6.scores.csv) |
| Contextes supplémentaires | Hors chronométrage | [JSON](tools/kernel-0.6.contexts.json) | [CSV](tools/kernel-0.6.contexts.scores.csv) |

Pour vérifier les archives hors ligne depuis la racine du dépôt, Python 3 suffit.

```sh
python3 blood/tools/test_kernel_audit.py
python3 blood/tools/kernel_replay.py --require-full --require-match --require-speed --show-speed
python3 blood/tools/kernel_replay.py --csv blood/tools/kernel-0.6-single.csv --require-full --require-match --require-speed --show-speed
python3 blood/tools/kernel_scores.py
python3 blood/tools/kernel_scores.py --contexts blood/tools/kernel-0.6.contexts.json
```

Pour exécuter les modèles, définis `Q3`, `Q35` et `Q25` avec les chemins absolus des trois GGUF. Définis `LLAMA_CUDA` et `LLAMA_VULKAN` avec les deux chemins de `llama-server`, chacun à côté de ses bibliothèques d’origine. La capture des scores demande plusieurs Gio temporaires. Le deuxième bloc de commandes utilise aussi le compilateur Blood.

```sh
./build-blood.sh cuda vulkan llama
for batch in 4 1
do
  python3 blood/tools/kernel_replay.py --blood ./dist-blood/llama-blood --batch "$batch" \
    --q3 "$Q3" --q35 "$Q35" --q25 "$Q25" --require-full --require-match
done
python3 blood/tools/qwen_chat.py --blood ./dist-blood/llama-blood \
  --q3 "$Q3" --q35 "$Q35" --q25 "$Q25" --cuda "$LLAMA_CUDA" --vulkan "$LLAMA_VULKAN"
python3 blood/tools/qwen_text.py --blood ./dist-blood/llama-blood \
  --q3 "$Q3" --q35 "$Q35" --q25 "$Q25" --cuda "$LLAMA_CUDA" --vulkan "$LLAMA_VULKAN"
python3 blood/tools/kernel_contexts.py --blood ./dist-blood/llama-blood \
  --q3 "$Q3" --q35 "$Q35" --q25 "$Q25" --cuda "$LLAMA_CUDA" --vulkan "$LLAMA_VULKAN"
```

```sh
for cases in kernel-0.6.csv kernel-0.6.contexts.json
do
  case "$cases" in
    *.json) option=--contexts ;;
    *.csv)  option=--csv ;;
  esac
  python3 blood/tools/kernel_scores.py "$option" "blood/tools/$cases" --kernels ./dist-blood \
    --q3 "$Q3" --q35 "$Q35" --q25 "$Q25" \
    --cuda "$(dirname "$LLAMA_CUDA")" --vulkan "$(dirname "$LLAMA_VULKAN")"
done
```

Pour refaire les mesures, compile aussi la version 0.5 dans un dossier séparé et indique le chemin de son exécutable `llama-blood` dans `BLOOD05`. Chaque version doit conserver ses propres fichiers GPU à côté de son exécutable.

```sh
for batch in 4 1
do
  dir="mesures-batch-$batch"
  mkdir "$dir" || exit 1
  python3 blood/tools/kernel_benchmark.py --previous "$BLOOD05" --blood ./dist-blood/llama-blood \
    --logs "$dir" --output "$dir/speed.csv" --batch "$batch" --repeats 5 \
    --require-match --require-speed --q3 "$Q3" --q35 "$Q35" --q25 "$Q25" \
    --cuda "$LLAMA_CUDA" --vulkan "$LLAMA_VULKAN" || exit 1
done
```
