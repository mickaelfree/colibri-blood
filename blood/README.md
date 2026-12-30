# Colibri Blood

Un moteur OLMoE pour CPU écrit en [Blood 0.0.26](https://github.com/anomalyco/blood/releases/tag/v0.0.26), porté depuis [Colibri 2.5.0](https://github.com/JustVugg/colibri/tree/250de8cee0a18a2fb5c4fb6ce5cf5a0d8532b5ca). Le binaire convertit un modèle Hugging Face, traite le texte et génère les réponses en local. Il fonctionne sans Python, sans appel au moteur C et sans connexion réseau une fois les fichiers présents.

Le portage concerne **OLMoE en int8 sur CPU**. Les autres architectures, les fichiers GGUF, les accélérateurs GPU, le serveur HTTP et l’application de bureau restent dans le projet d’origine. Les commandes de ce guide utilisent uniquement le nouveau moteur.

## Compiler

Installe le compilateur Blood 0.0.26 avec sa bibliothèque standard et Clang. La version testée sur Linux x86-64 utilise Clang 22.1.8. Si plusieurs versions sont installées, la variable `BLOOD_CC` permet de sélectionner le compilateur. Blood signale un problème de vectorisation avec Clang 23.1.5.

Depuis la racine du fork sur la branche `blood`, exécute ces commandes.

```sh
cd blood
blood check
blood lint
blood test --release --engine native
blood build -o colibri-blood
./colibri-blood --help
```

## Préparer le modèle

Si tu as déjà le répertoire OLMoE int8 produit par Colibri, utilise-le directement. Pour partir des poids originaux, récupère [OLMoE-1B-7B-0125-Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/tree/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e) avec les trois fichiers Safetensors et les fichiers JSON. Prévois environ 22 Go pendant la conversion. La commande suivante utilise le client Hugging Face pour le téléchargement initial.

```sh
hf download allenai/OLMoE-1B-7B-0125-Instruct \
  --revision b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e \
  --local-dir ./olmoe-hf
./colibri-blood convert ./olmoe-hf ./olmoe-int8
./colibri-blood info ./olmoe-int8
```

La destination de `convert` doit être nouvelle. Le convertisseur lit les projections séparées `gate_proj`, `up_proj` et `down_proj`, conserve les poids denses F32, BF16 ou F16 et écrit les experts int8 avec une échelle F32 par ligne. Le fichier `config.json` arrive en dernier pour éviter d’ouvrir un modèle partiellement écrit.

## Discuter

```sh
./colibri-blood ask ./olmoe-int8 "Quelle est la capitale de la France ?" --tokens 32
./colibri-blood chat ./olmoe-int8 --tokens 128 --cache 4 --stats
```

Dans `chat`, chaque ligne déclenche une réponse. `/reset` efface la conversation en conservant le cache des experts. `/quit` arrête le programme. Les commandes `ask` et `chat` suivent le gabarit d’OLMoE-1B-7B-0125-Instruct. Ce modèle est principalement anglophone.

Pour une complétion brute, utilise `generate`. Pour examiner les identifiants avant et après génération, utilise `encode` et `ids`.

```sh
./colibri-blood generate ./olmoe-int8 "The capital of France is" --tokens 12
./colibri-blood encode ./olmoe-int8 "The capital of France is"
./colibri-blood ids ./olmoe-int8 '[510,5347,273,6181,310]' --tokens 12
```

Le décodage choisit le token le plus probable. Les commandes texte s’arrêtent sur les tokens spéciaux. `ids` et `verify` produisent un nombre fixe de tokens pour permettre les comparaisons. La fenêtre compte au maximum 4 096 tokens, historique, prompt et génération demandée compris. Le moteur traite une séquence à la fois sur un seul thread.

## Mémoire et calcul

Le moteur conserve les matrices denses en F32, le cache des clés et valeurs de l’attention et un nombre limité d’experts par couche. Les autres experts restent sur disque. Un défaut de cache entraîne une lecture ciblée des poids et de leurs échelles. Une fois le cache rempli, le moteur remplace l’expert utilisé le moins récemment. Un SSD est conseillé.

Sur le modèle 0125, 8 experts sur 64 participent à chaque couche. Avec `--cache 4`, le cache des experts occupe au plus environ 385 Mio, en plus des poids denses, de l’historique, des allocations temporaires et du cache disque du système. `--stats` écrit la durée du traitement et les compteurs cumulés sur la sortie d’erreur. Le chargement initial est exclu de la durée affichée.

| Fichier | Fonction |
| --- | --- |
| [model.blood](model.blood) et [convert.blood](convert.blood) | Validation, index des fichiers et conversion int8 |
| [engine.blood](engine.blood) et [math.blood](math.blood) | Attention causale, RMSNorm, RoPE, routage top-k, SwiGLU, produits scalaires SIMD et gestion des caches |
| [tokenizer.blood](tokenizer.blood) et [unicode.blood](unicode.blood) | BPE par octets, tokens ajoutés et normalisation NFC |
| [main.blood](main.blood) et [chat.blood](chat.blood) | Commandes, génération et conversation |

## Vérifier la parité

Les tests Blood fonctionnent sans modèle. Pour comparer aussi les deux convertisseurs et les deux moteurs, le test facultatif ci-dessous construit un petit modèle déterministe local. Il nécessite Python avec les [dépendances de test de Colibri](../c/tools/oracle-requirements.txt) et un compilateur C avec OpenMP.

```sh
make -C ../c olmoe
python3 tools/parity.py ./colibri-blood
```

Le test compare les octets de chaque tenseur, les huit tokens de référence avec quatre tailles de cache et 93 tokens supplémentaires calculés par le moteur C sur quatre prompts. Il vérifie aussi qu’une mauvaise référence et des entrées invalides font échouer la commande.

Pour tester un autre modèle, utilise une référence qui correspond à ses poids exacts. Un fichier JSON contient `prompt_ids` et `full_ids`, deux tableaux d’entiers. Le second commence par le premier et se poursuit avec la suite attendue.

```sh
./colibri-blood verify ./olmoe-int8 reference.json --cache 4 --stats
```

Le code de sortie vaut 0 si tous les tokens correspondent, 1 si la prédiction diffère et 2 en cas d’erreur de lecture ou d’utilisation.

## Origine et licence

Portage des routines de [olmoe.c](../c/olmoe.c), [tok.h](../c/tok.h), [qwen38_nfc.h](../c/qwen38_nfc.h) et [convert_olmoe_merged.py](../c/tools/convert_olmoe_merged.py). Le code de Colibri est distribué sous [licence Apache 2.0](../LICENSE). Voir [NOTICE](../NOTICE) et les [mentions tierces](../THIRD_PARTY_NOTICES.md).

Les tables Unicode de Colibri ont été réorganisées pour Blood avec `python3 tools/unicode_tables.py`. Voir la [licence Unicode](UNICODE-LICENSE.txt). Les outils Python de ce dossier servent à la vérification et à la régénération des tables. Le dépôt ne contient aucun poids.
