# Llama Blood 0.4 et llama.cpp sur une RTX 2080 SUPER

Ces mesures comparent deux serveurs locaux sur les mêmes fichiers GGUF Q4_K_M. La référence est le **llama-server officiel de [llama.cpp b13810](https://github.com/ggml-org/llama.cpp/releases/tag/b13810)**, révision [2bbde6cd1](https://github.com/ggml-org/llama.cpp/tree/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d). Le [comparatif Colibri C de la version 0.3](BENCHMARKS.md) concerne un autre moteur.

Chaque valeur est la médiane de six essais à chaud. Pour les deux colonnes en millisecondes, la première valeur correspond à **llama.cpp** et la seconde à **Blood**. Un écart positif indique un débit de décodage supérieur pour Blood. Le préfixe commun compte les identifiants de sortie identiques avant la première divergence. Il ne mesure pas la qualité du texte.

## Question en français

« Explique simplement pourquoi le ciel est bleu et donne un exemple. » au format de conversation Qwen. L’entrée comprend 23 tokens pour Qwen2.5 et Qwen3, 21 pour Qwen3.5.

| Qwen | Pilote | llama.cpp tok/s | Blood tok/s | Écart | Premier token ms | Requête ms | Préfixe commun |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1,5B | CUDA | 199,1 | 205,6 | +3,3 % | 10,5 / 39,0 | 651,0 / 657,7 | 105/128 |
| Qwen2.5 1,5B | Vulkan | 142,8 | 190,1 | +33,1 % | 18,6 / 43,2 | 911,9 / 715,0 | 128/128 |
| Qwen3 0,6B | CUDA | 351,4 | 372,7 | +6,1 % | 6,0 / 18,4 | 369,6 / 359,7 | 26/128 |
| Qwen3 0,6B | Vulkan | 288,4 | 355,9 | +23,4 % | 8,7 / 22,0 | 450,3 / 382,2 | 128/128 |
| Qwen3.5 0,8B | CUDA | 191,2 | 344,2 | +80,0 % | 25,0 / 18,5 | 693,0 / 395,7 | 30/128 |
| Qwen3.5 0,8B | Vulkan | 242,5 | 358,8 | +47,9 % | 29,0 / 20,1 | 549,5 / 374,6 | 128/128 |

Sur ce dialogue, Blood décode davantage de tokens par seconde dans les six configurations et termine la requête plus vite dans cinq cas. Sur Qwen2.5 sous CUDA, les 28,5 ms supplémentaires avant le premier token dépassent le temps gagné au décodage. La latence totale y est pratiquement à égalité. Sous Vulkan, les trois continuations sont identiques à celles de llama.cpp. Sous CUDA, elles divergent après 105, 26 et 30 tokens respectivement.

Les écarts fluctuent avec la charge. Sur Qwen3.5 en CUDA par exemple, les six débits vont de 137 à 232 tok/s avec llama.cpp et de 253 à 355 tok/s avec Blood. Le gain médian de 80 % observé sur ce lot ne constitue pas une garantie. Les séries de contrôle ci-dessous montrent la sensibilité du résultat au protocole.

## Deux autres entrées

La suite « 1, 2, 3, 4, 5, 6, » représente 17 tokens. Elle favorise la prédiction de motifs déjà vus. Les deux moteurs produisent ici les mêmes 128 tokens dans les six configurations.

| Qwen | Pilote | llama.cpp tok/s | Blood tok/s | Écart | Premier token ms | Requête ms | Préfixe commun |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1,5B | CUDA | 202,1 | 281,3 | +39,2 % | 9,8 / 26,7 | 640,2 / 484,8 | 128/128 |
| Qwen2.5 1,5B | Vulkan | 126,7 | 254,7 | +101,1 % | 20,9 / 29,0 | 1026,2 / 533,3 | 128/128 |
| Qwen3 0,6B | CUDA | 353,7 | 528,9 | +49,5 % | 6,3 / 11,3 | 366,9 / 254,6 | 128/128 |
| Qwen3 0,6B | Vulkan | 295,7 | 469,3 | +58,7 % | 8,6 / 15,2 | 438,7 / 286,4 | 128/128 |
| Qwen3.5 0,8B | CUDA | 236,8 | 482,7 | +103,8 % | 21,6 / 14,1 | 561,7 / 277,4 | 128/128 |
| Qwen3.5 0,8B | Vulkan | 201,6 | 418,3 | +107,5 % | 30,9 / 17,8 | 665,8 / 324,4 | 128/128 |

L’amorce « In 1969, the first astronaut to walk on the Moon was » comprend 16 tokens. Certaines continuations se répètent sur ce test. Sa désignation interne `long` se rapporte à la continuation. Les trois prompts sont courts.

| Qwen | Pilote | llama.cpp tok/s | Blood tok/s | Écart | Premier token ms | Requête ms | Préfixe commun |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1,5B | CUDA | 214,9 | 311,6 | +45,0 % | 8,4 / 21,2 | 601,2 / 429,2 | 128/128 |
| Qwen2.5 1,5B | Vulkan | 177,1 | 284,1 | +60,4 % | 16,2 / 24,4 | 742,1 / 477,0 | 42/128 |
| Qwen3 0,6B | CUDA | 330,6 | 435,0 | +31,6 % | 6,2 / 10,1 | 391,5 / 307,4 | 128/128 |
| Qwen3 0,6B | Vulkan | 296,6 | 406,8 | +37,2 % | 8,6 / 12,9 | 438,6 / 325,9 | 128/128 |
| Qwen3.5 0,8B | CUDA | 275,4 | 849,3 | +208,4 % | 16,1 / 12,3 | 478,2 / 161,8 | 128/128 |
| Qwen3.5 0,8B | Vulkan | 164,4 | 695,6 | +323,1 % | 48,0 / 15,6 | 824,5 / 202,2 | 128/128 |

## Contrôle avec un token à la fois

Le même dialogue est rejoué en mode `--batch 1` dans Blood. Ce mode désactive à la fois le traitement du prompt par lots de quatre et la vérification des suites déjà vues. La référence est remesurée pendant ce contrôle. Les fréquences de la carte, le bureau et la charge du système peuvent varier entre les séries.

| Qwen | Pilote | llama.cpp tok/s | Blood tok/s | Écart | Premier token ms | Requête ms | Préfixe commun |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1,5B | CUDA | 198,5 | 209,8 | +5,7 % | 10,0 / 85,7 | 650,9 / 697,6 | 105/128 |
| Qwen2.5 1,5B | Vulkan | 209,3 | 206,2 | -1,5 % | 13,8 / 87,4 | 621,8 / 704,4 | 128/128 |
| Qwen3 0,6B | CUDA | 318,3 | 385,7 | +21,2 % | 7,6 / 38,8 | 408,3 / 373,9 | 26/128 |
| Qwen3 0,6B | Vulkan | 299,2 | 377,5 | +26,2 % | 8,4 / 42,4 | 434,1 / 382,3 | 128/128 |
| Qwen3.5 0,8B | CUDA | 239,8 | 353,7 | +47,5 % | 21,9 / 41,3 | 555,9 / 403,7 | 30/128 |
| Qwen3.5 0,8B | Vulkan | 233,2 | 357,5 | +53,3 % | 28,1 / 42,7 | 573,1 / 401,5 | 128/128 |

Les identifiants de Blood sont identiques en lots de quatre et en mode unitaire sur ce dialogue. Sous Vulkan avec Qwen2.5, la référence varie de 142,8 à 209,3 tok/s selon la série. L’écart mesuré en mode unitaire est de −1,5 % pour Blood. Ces écarts entre séries empêchent d’attribuer tous les gains à une seule optimisation.

## Protocole et limites

- Linux x86-64, Intel Core i9-9900K, RTX 2080 SUPER 8 Gio, pilote NVIDIA 620.85.02, Blood 0.0.26, Clang 22, CUDA 13.5 avec cible `sm_75`. Le bureau reste actif. Ces essais ne mesurent ni le démarrage à froid ni les performances en charge multi-utilisateur.
- Les deux serveurs restent chargés pour une paire modèle/pilote. Un seul reçoit une requête à la fois. Après une chauffe exclue pour chaque entrée et chaque serveur, l’ordre des appels alterne sur six paires. Chaque requête repart d’un contexte vide avec `cache_n=0`, une limite de 4 096 et les mêmes [identifiants de prompt](tools/refs).
- Pour llama.cpp, `-np 1 -t 8 -ngl all --no-cache-prompt`, appareil `CUDA0` ou `Vulkan0`. Les journaux confirment 29/29 couches sur le GPU pour Qwen2.5 et Qwen3, 25/25 pour Qwen3.5, couche de sortie comprise. Pour Blood, `--graph on` impose le graphe résident. Les embeddings sont lus par le CPU. Les options de calcul des deux moteurs restent celles de leurs distributions respectives.
- Les requêtes `POST /completion` utilisent `n_predict=128`, `temperature=0`, `top_k=1`, `ignore_eos=true`, `cache_prompt=false`, `return_tokens=true` et `stream=false`. Les 128 tokens sont imposés pour mesurer un travail de même longueur. En usage courant, une réponse peut s’arrêter bien plus tôt.
- Le premier token vient du traitement du prompt. Le débit vaut `127000 / predicted_ms`, conformément au [calcul de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/tools/server/server-common.h#L519-L540). Le délai du premier token est le `prompt_ms` interne, hors tokenisation. La durée de la requête est mesurée par le client local jusqu’à la lecture du JSON. Elle comprend la communication locale et la sérialisation.
- Blood vérifie les suites proposées par le modèle en lots de quatre quand le début de la séquence se répète. Les suites rejetées ne comptent pas dans le débit. Il n’y a pas de modèle auxiliaire. llama.cpp est lancé avec ses réglages de décodage standard. Des différences numériques peuvent modifier les tokens gloutons et le coût des suites suivantes. Les essais ne démontrent pas une équivalence générale avec llama.cpp.
- Les résultats se limitent à ces poids et à cette carte. Le Qwen2.5 7B disponible localement utilise les projections séparées. Il est exclu de ce comparatif de graphes résidents.

## Données et reproduction

[216 mesures en mode par défaut](tools/llama-0.4.csv) · [72 mesures de contrôle](tools/llama-0.4-single.csv) · [Sorties par empreinte SHA-256](tools/llama-0.4-tokens.json) · [Protocole exécutable](tools/llama_benchmark.py)

Chaque ligne CSV référence la liste des tokens de sortie par son empreinte. Celle-ci est calculée sur la liste encodée par `json.dumps(tokens).encode()` en Python. Les fichiers de poids, les journaux locaux et les exécutables de référence sont exclus du dépôt.

| Source des poids | SHA-256 du GGUF |
| --- | --- |
| [Qwen2.5 1,5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` |
| [Qwen3 0,6B](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b) | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| [Qwen3.5 0,8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0) | `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517` |

Les archives Linux x64 de la version officielle b13810 sont `llama-b13810-bin-ubuntu-cuda-13.5-x64.tar.gz` (SHA-256 `ae37ea1cc1e2cc9aeb242153aca3c4229e1f97c4c42b6e513cbe3016f14c51dd`) et `llama-b13810-bin-ubuntu-vulkan-x64.tar.gz` (SHA-256 `844df871a1cf1a080d92d61318f2ce6608589b24d2585fd34e65ae47c57093d9`). Les empreintes ont été vérifiées après téléchargement.

Depuis la racine du fork, définis les variables `Q25`, `Q3`, `Q35` avec les chemins des trois GGUF et `LLAMA_CUDA`, `LLAMA_VULKAN` avec les chemins des deux exécutables llama-server. Conserve leurs bibliothèques dans les dossiers d’origine. La première chauffe CUDA peut prendre plusieurs minutes.

```sh
./build-blood.sh llama cuda vulkan
python3 blood/tools/llama_benchmark.py --blood ./dist-blood/llama-blood \
  --cuda "$LLAMA_CUDA" --vulkan "$LLAMA_VULKAN" --q25 "$Q25" --q3 "$Q3" --q35 "$Q35" \
  --rounds 6 --tokens 128 --logs /tmp/llama-default --output /tmp/llama-default.csv
python3 blood/tools/llama_benchmark.py --blood ./dist-blood/llama-blood \
  --cuda "$LLAMA_CUDA" --vulkan "$LLAMA_VULKAN" --q25 "$Q25" --q3 "$Q3" --q35 "$Q35" \
  --batch 1 --prompts dialog --rounds 6 --tokens 128 --logs /tmp/llama-single --output /tmp/llama-single.csv
```

Le [mode de mesure intégré à Blood](LLAMA.md#mesurer-un-modèle-en-blood) fonctionne aussi sans serveur ni Python.
