# Qwen avec Blood 0.6 et llama.cpp sur RTX 2080 SUPER

Sur les trois GGUF Q4_K_M testés, **les 18 générations de 128 tokens reproduisent exactement celles de llama.cpp**. Les deux modes Blood donnent ce résultat, avec et sans anticipation. L’audit séparé confirme aussi l’égalité bit à bit des 424 083 456 scores de sortie en FP32 par mode.

En mode par défaut, le débit médian de décodage progresse de **+4,7 % à +46,0 %** par rapport à Blood 0.5 selon le cas. La médiane des 18 gains atteint +17,9 %. Face à llama.cpp, les gains vont de +20,7 % à +288,5 %. Ces chiffres concernent le décodage à chaud sur une seule machine.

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

- **Dialogue** reprend la demande « Explique simplement pourquoi le ciel est bleu et donne un exemple. » au format de conversation du modèle.
- **Lune** complète « In 1969, the first astronaut to walk on the Moon was ». Le nom historique de ce prompt court dans les CSV est `long`.
- **Suite** complète « 1, 2, 3, 4, 5, 6, ». Les 128 tokens produits ne comportent que 12 identifiants distincts sur les trois modèles.

La suite et certaines réponses à « Lune » contiennent beaucoup de répétitions. Sur Qwen3.5, la réponse à « Lune » comporte 20 identifiants distincts sur 128 tokens. Ces cas favorisent l’anticipation. Le dialogue et le contrôle unitaire donnent de meilleurs repères pour un texte peu répétitif.

### Mode par défaut avec anticipation

Blood peut vérifier jusqu’à quatre positions ensemble quand une suite se répète dans le contexte. Seuls les tokens acceptés comptent. Il n’y a aucun modèle auxiliaire. llama.cpp conserve son décodage standard.

| Modèle | Pilote | Entrée | llama.cpp | Blood 0.5 | Blood 0.6 | Gain sur 0.5 | Gain sur llama.cpp |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1,5B | CUDA | Dialogue | 241,5 | 250,6 | **291,5** | +16,3 % | +20,7 % |
| Qwen3 0,6B | CUDA | Dialogue | 358,6 | 393,7 | **442,8** | +12,5 % | +23,5 % |
| Qwen3.5 0,8B | CUDA | Dialogue | 335,2 | 414,2 | **466,9** | +12,7 % | +39,3 % |
| Qwen2.5 1,5B | Vulkan | Dialogue | 218,2 | 237,8 | **290,4** | +22,1 % | +33,1 % |
| Qwen3 0,6B | Vulkan | Dialogue | 298,0 | 401,8 | **505,2** | +25,7 % | +69,6 % |
| Qwen3.5 0,8B | Vulkan | Dialogue | 267,3 | 412,6 | **432,2** | +4,7 % | +61,7 % |
| Qwen2.5 1,5B | CUDA | Lune | 241,2 | 355,0 | **439,5** | +23,8 % | +82,2 % |
| Qwen3 0,6B | CUDA | Lune | 357,1 | 435,0 | **535,5** | +23,1 % | +50,0 % |
| Qwen3.5 0,8B | CUDA | Lune | 311,4 | 928,1 | **1 146,6** | +23,5 % | +268,1 % |
| Qwen2.5 1,5B | Vulkan | Lune | 211,1 | 323,6 | **371,5** | +14,8 % | +76,0 % |
| Qwen3 0,6B | Vulkan | Lune | 306,0 | 458,6 | **548,2** | +19,5 % | +79,2 % |
| Qwen3.5 0,8B | Vulkan | Lune | 272,1 | 820,4 | **875,5** | +6,7 % | +221,7 % |
| Qwen2.5 1,5B | CUDA | Suite | 243,5 | 578,0 | **767,9** | +32,9 % | +215,4 % |
| Qwen3 0,6B | CUDA | Suite | 384,8 | 834,8 | **1 218,5** | +46,0 % | +216,6 % |
| Qwen3.5 0,8B | CUDA | Suite | 302,6 | 929,5 | **1 175,7** | +26,5 % | +288,5 % |
| Qwen2.5 1,5B | Vulkan | Suite | 215,2 | 497,2 | **550,7** | +10,8 % | +155,9 % |
| Qwen3 0,6B | Vulkan | Suite | 323,7 | 876,2 | **993,1** | +13,3 % | +206,8 % |
| Qwen3.5 0,8B | Vulkan | Suite | 270,3 | 818,6 | **866,0** | +5,8 % | +220,4 % |

### Un token à la fois

Le réglage `--batch 1` désactive l’anticipation au décodage. La préparation du prompt conserve ses produits matriciels par blocs. Le gain minimal mesuré dans cette deuxième série est de +6,4 % sur la version 0.5 et de +12,9 % sur llama.cpp.

| Modèle | Pilote | Entrée | llama.cpp | Blood 0.5 | Blood 0.6 | Gain sur 0.5 | Gain sur llama.cpp |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1,5B | CUDA | Dialogue | 244,5 | 235,9 | **279,6** | +18,6 % | +14,4 % |
| Qwen3 0,6B | CUDA | Dialogue | 382,7 | 417,7 | **493,8** | +18,2 % | +29,0 % |
| Qwen3.5 0,8B | CUDA | Dialogue | 335,0 | 393,5 | **439,5** | +11,7 % | +31,2 % |
| Qwen2.5 1,5B | Vulkan | Dialogue | 219,1 | 230,4 | **285,0** | +23,7 % | +30,0 % |
| Qwen3 0,6B | Vulkan | Dialogue | 327,7 | 405,9 | **512,1** | +26,2 % | +56,3 % |
| Qwen3.5 0,8B | Vulkan | Dialogue | 263,1 | 394,0 | **421,7** | +7,0 % | +60,3 % |
| Qwen2.5 1,5B | CUDA | Lune | 241,3 | 241,8 | **281,9** | +16,6 % | +16,8 % |
| Qwen3 0,6B | CUDA | Lune | 377,5 | 412,8 | **498,9** | +20,9 % | +32,2 % |
| Qwen3.5 0,8B | CUDA | Lune | 337,6 | 400,0 | **449,9** | +12,5 % | +33,3 % |
| Qwen2.5 1,5B | Vulkan | Lune | 222,0 | 233,7 | **284,8** | +21,9 % | +28,2 % |
| Qwen3 0,6B | Vulkan | Lune | 321,1 | 410,2 | **514,6** | +25,4 % | +60,3 % |
| Qwen3.5 0,8B | Vulkan | Lune | 261,9 | 395,2 | **422,2** | +6,8 % | +61,2 % |
| Qwen2.5 1,5B | CUDA | Suite | 249,4 | 241,6 | **281,5** | +16,5 % | +12,9 % |
| Qwen3 0,6B | CUDA | Suite | 376,4 | 433,0 | **475,1** | +9,7 % | +26,2 % |
| Qwen3.5 0,8B | CUDA | Suite | 335,0 | 401,9 | **441,1** | +9,8 % | +31,7 % |
| Qwen2.5 1,5B | Vulkan | Suite | 227,0 | 233,1 | **286,9** | +23,1 % | +26,4 % |
| Qwen3 0,6B | Vulkan | Suite | 321,4 | 412,7 | **516,4** | +25,1 % | +60,7 % |
| Qwen3.5 0,8B | Vulkan | Suite | 266,9 | 397,0 | **422,5** | +6,4 % | +58,3 % |

Les deux tableaux proviennent de séries distinctes. Les performances de llama.cpp changent aussi entre les deux séries. Pour comparer les moteurs, utilise les valeurs d’une même ligne. Sur une entrée peu répétitive, l’anticipation peut coûter plus cher que les tokens qu’elle économise.

## Latence sur le dialogue

Chaque cellule donne les médianes dans l’ordre **llama.cpp / Blood 0.5 / Blood 0.6** avec les réglages par défaut. La première durée est le `prompt_ms` interne, sur une entrée déjà tokenisée. La deuxième va de l’envoi de la requête HTTP à la lecture intégrale du JSON, sans streaming. Sur les trois entrées réunies, Blood 0.6 termine la requête entière plus vite que les deux autres moteurs dans 18 cas sur 18.

| Modèle | Pilote | Premier token (ms) | Requête entière (ms) |
| --- | --- | ---: | ---: |
| Qwen2.5 1,5B | CUDA | 8,9 / 29,4 / 8,1 | 535,7 / 538,5 / 444,4 |
| Qwen3 0,6B | CUDA | 6,2 / 15,4 / 5,0 | 361,4 / 351,8 / 294,0 |
| Qwen3.5 0,8B | CUDA | 14,5 / 16,1 / 7,7 | 397,3 / 323,3 / 280,7 |
| Qwen2.5 1,5B | Vulkan | 13,2 / 34,4 / 17,9 | 599,1 / 568,8 / 455,5 |
| Qwen3 0,6B | Vulkan | 8,2 / 18,6 / 8,6 | 457,1 / 334,7 / 263,9 |
| Qwen3.5 0,8B | Vulkan | 23,4 / 18,3 / 13,6 | 498,8 / 330,2 / 310,6 |

Sur le dialogue, le premier token peut arriver plus tard que dans llama.cpp. C’est le cas de Qwen3 et de Qwen2.5 sur Vulkan. Le gain de décodage compense ce délai sur les 128 tokens mesurés. Pour des réponses très courtes, la latence du prompt peut peser davantage.

## Protocole

- Linux x86-64, Core i9-9900K, RTX 2080 SUPER 8 Gio, pilote NVIDIA 620.85.02, Blood 0.0.26, Clang 22.1.8, glslc 2026.4 et CUDA 13.5.37 avec cible `sm_75`. Le bureau reste actif. Les fréquences et la charge peuvent varier. Deux compilations de contrôle avec `nvcc -O3 -use_fast_math` et les compilateurs hôtes GCC 15.3 et 16.2.1 ont produit le même fichier CUDA, octet pour octet.
- Les deux versions officielles de [llama.cpp b13810](https://github.com/ggml-org/llama.cpp/releases/tag/b13810) correspondent à la [révision 2bbde6cd1](https://github.com/ggml-org/llama.cpp/tree/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d). Les [sources et empreintes des trois modèles et des deux distributions](LLAMA-BENCHMARKS.md#données-et-reproduction) restent celles du protocole initial. Le témoin Blood est la [révision b1b8dc3](https://github.com/mickaelfree/colibri-blood/tree/b1b8dc3195a0a69005a119655ad24ba4e73c6d15).
- Un seul serveur occupe le GPU à la fois. Pour chaque paire modèle/pilote, le premier bloc enchaîne llama.cpp, Blood 0.5 et Blood 0.6. Le deuxième inverse l’ordre des moteurs et des entrées. Chaque bloc exclut une chauffe par entrée et conserve 5 répétitions. Chaque série contient donc 540 mesures.
- `llama-server` utilise `-np 1 -t 8 -ngl all --no-cache-prompt` et `CUDA0` ou `Vulkan0`. Le [pilote du test](tools/llama_benchmark.py) vérifie que toutes les couches sont sur le GPU et que Blood utilise le graphe résident avec `--graph on`. Chaque requête repart d’un contexte vide de capacité 4 096 avec exactement les [mêmes identifiants d’entrée](tools/refs).
- `POST /completion` fixe `temperature=0`, `top_k=1`, `cache_prompt=false`, `ignore_eos=true`, `n_predict=128`, `return_tokens=true` et `stream=false`. Le lanceur refuse une réutilisation de cache, une longueur inattendue ou une sortie instable, y compris pendant la chauffe.
- Le premier token vient du traitement du prompt. Le débit suit le [calcul de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/tools/server/server-common.h#L519-L540), soit `127000 / predicted_ms`. Le contrôle de vitesse exige que la médiane de Blood 0.6 atteigne ou dépasse chacune des deux autres dans chaque cas. Cette condition porte sur le décodage, sans marge de tolérance. Elle ne s’applique ni au chargement à froid ni au délai du premier token.

## Vérification de tous les logits

Le [contrôle des scores](tools/kernel_scores.py) compile deux programmes Blood distincts hors chronométrage. La [sonde de référence](tools/reference/main.blood.in) charge les bibliothèques authentifiées de la distribution officielle. La [sonde du moteur](tools/kernel-scores.blood.in) lit la ligne des scores avant chaque choix. Les deux génèrent librement à partir du prompt. Le vérificateur compare leurs identifiants au serveur officiel et leurs empreintes SHA-256 calculées sur tous les octets FP32, dans l’ordre des positions puis du vocabulaire. Il conserve les empreintes, les dimensions et les identifiants. Le moteur distribué fonctionne indépendamment de libllama et de GGML.

Un second corpus de [600 générations hors chronométrage](tools/kernel_contexts.py) couvre 93 longueurs d’entrée entre 1 et 4 064 tokens, six textes avec 128 tokens générés et une demande courte avec 16 tokens, pour chaque modèle et chaque pilote. Les longueurs contrôlées emploient des préfixes d’un passage répété, suivis de 32 tokens générés. Elles couvrent notamment les seuils de 256, 512 et 2 048 positions ainsi que la fin du contexte. Les deux modes ont reproduit les 22 560 tokens et les 4 152 483 840 scores par mode. Pour 61 des 300 combinaisons de modèle et d’entrée, les deux pilotes de référence produisent des suites différentes.

Les 45 variantes CUDA ont été compilées et leurs symboles vérifiés pour les 13 cibles de ce compilateur (`sm_75`, `sm_80`, `sm_86`, `sm_87`, `sm_88`, `sm_89`, `sm_90`, `sm_100`, `sm_110`, `sm_103`, `sm_120`, `sm_121`, `sm_107`). Seule la cible `sm_75` a été exécutée. Les 72 modules SPIR-V ont passé `spirv-val`. Les contrôles CUDA de mémoire et d’initialisation et les couches de validation Vulkan ont été utilisés sur des requêtes distinctes du chronométrage.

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
