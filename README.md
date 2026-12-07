---
title: "1.1 IAG - Introduction à l'Intelligence Générative"
description: "Découvre l'IA générative et les LLMs : leur histoire, leur fonctionnement, leurs usages et leurs limites."
show_toc: true
---

## Introduction

Ce cours va vous permettre de comprendre ce que sont les LLMs comme ChatGPT, que l’on utilise quotidiennement. Les LLMs font partie des IAG, pour Intelligence Artificielle Générative, en opposition aux Intelligences Artificielles « traditionnelles » : elles ne se limitent plus à la prédiction ou à la classification, mais sont capables de générer des données nouvelles en s’appuyant sur un apprentissage s’appuyant sur de grandes quantités de données.

Les IAG sont devenues incontournables, y compris au sein des formations. Cependant, elles ne sont pas sans risques, comme nous le verrons ci-dessous. C’est pourquoi nous vous proposons quelques bonnes pratiques à intégrer.

![](images/les-formes-d-ia.webp)

Les LLMs ne sont qu’un sous-domaine de l’intelligence artificielle. L’IA est un ensemble de techniques, qui s’appuient sur différents types d’algorithmes. Le Machine Learning consiste à entraîner un « modèle » en lui présentant un ensemble de données en entrée, et les sorties attendues, afin qu’il puisse établir une généralisation, permettant d’obtenir la sortie attendue (une classification, c’est-à-dire un type de données, par exemple « chien » ou « chat », ou une régression, c’est-à-dire une valeur, par exemple le prix d’un bien immobilier) en fonction des caractéristiques des données en entrée. Le Deep Learning, s’appuyant sur des réseaux de neurones, permet d’apprendre de façon plus autonome, sur des vastes données, et permettent de traiter notamment le langage naturel, les images ou le son. Les IAG (dont les LLMs) s’appuient enfin des types de réseaux de neurones particuliers, et apprennent sans intervention humaine en utilisant les données statistiques pour prédire les données en sortie.

## Objectifs

À la fin de ce cours, vous serez capable de :

- ✅ Comprendre les bases du fonctionnement des LLMs
- ✅ Consulter des LLMs pour obtenir des résultats précis
- ✅ Saisir les limites des LLMs
- ✅ Comprendre les questions de confidentialité des données en entreprise

## 1. Un bref historique

Aujourd’hui, ChatGPT est devenu incontournable. Il s’agit d’un LLM (Large Language Model), appartenant à la famille des IAG (Intelligence Artificielle Générative, c’est-à-dire capable de produire de nouvelles données) qui a révolutionné le monde de l’informatique.

Les origines remontent aux travaux sur le traitement du langage naturel (NLP). La problématique cruciale était de savoir comment un ordinateur, qui ne manipule que des données numériques (des 0 et des 1, permettant de coder tous les nombres) pouvait traiter du texte. On peut compter le nombre d’apparition de chaque mot dans un texte (en supprimant des mots qui n’ont pas de sens, comme les articles ou les conjonctions) et en traitant le contexte (le nombre de fois qu’un mot apparaît dans tous les documents, pour en déduire une forme d’importance sémantique). Mais on arrive vite à un souci : comment faire la différence entre le nom commun « marché », où l’on fait ses courses, et le participe passé « marché », où l’on ne court justement pas…

L’idée suivante a consisté à créer des vecteurs, et non plus de simples nombres, encodant une partie du sens de chaque mot. Il en est émergé de premières techniques, comme Glove ou Word2Vec, où l’on parle d’embedding (que l’on peut traduire par « plongement lexical », même si ce terme n’est guère utilisé). Un premier pas a été franchi avec ELMo, qui utilise une forme de mémoire, pour mieux encoder chaque mot.

Le tournant a été le papier intitulé « Attention is All You Need » d’une équipe de recherche de Google, qui présentait le concept de « transformeur » (ou « modèle auto-attentif »), une forme de réseau de neurones qui a l’avantage de pouvoir travailler en parallèle sur plusieurs mots d’une phrase et d’accélérer grandement l’apprentissage. Cela a permis l’émergence des LLM (Large Language Models). Pour plus d’information : [Understanding Google’s “Attention Is All You Need” Paper and Its Groundbreaking Impact](https://alok-shankar.medium.com/understanding-googles-attention-is-all-you-need-paper-and-its-groundbreaking-impact-c5237043540a).

![](images/bert.png)

Les premiers LLMs sont apparus en 2018, notamment grâce aux recherches de Google qui a lancé BERT (acronyme de Bidirectional Encoder Representations from Transformers), un encodeur qui a permis de faire un bond en avant dans la compréhension du langage naturel en encodant les mots sous forme de vecteurs, et en étant capable de déterminer les mots permettant de poursuivre une phrase, notamment. Parallèlement à Bert de Google, OpenAI a développé ChatGPT.

Les LLMs fonctionnent de façon statistique : dans la phrase « Le ciel est », statistiquement, le mot le plus probable est « bleu ». Ces statistiques sont déterminées de façon non supervisée, en entrainant le modèle sur de grandes quantités de texte.

Cette notion de statistique est primordiale : les LLMs n’ont aucune compréhension du monde, ils ne peuvent pas raisonner par analogie et ne font que générer des données en s’appuyant sur leur ensemble d’entrainement.

Ils ne donnent que l’illusion de comprendre, tout comme une calculatrice génère 10 quand on entre 7+3, sans savoir ce que sont 3, 7 ou 10.

![](images/genealogie-des-llms.jpg)

Depuis, le nombre de modèles a explosé, et de nouveaux modèles apparaissent très régulièrement, comme on peut le voir sur l’arbre généalogique ci-dessus.

## 2. Les modèles

Il existe de nombreux modèles d’IAG sur le marché, qui se divisent de plusieurs manières :

- Les IAGs open source / propriétaires
- Les IAG disposant d’un Chat / nécessitant l’utilisation d’une librairie

Nous nous concentrerons sur deux types d’IAG gratuites : les IAG disposant d’un site de Chatbot, les IAG proposant des services intégrés à des logiciels.

## 3. Les IAG : tour d'horizon

La technologie est devenue populaire à partir de novembre 2022 avec la sortie de ChatGPT-3.5, de la société OpenAI, puis ChatGPT-4 en mars 2023.  
Il existe de nombreux autres modèles sur le marché :

- Llama de Meta
- Claude d’Anthropic
- Mistral de MistralAI
- Gemini de Google
- …

Ainsi que les modèles open source disponibles notamment sur la plateforme Hugging Face.

On peut accéder à ces modèles soit en passant par une interface de chatbot en ligne, soit en interrogeant leur API, soit en installant un serveur local pour déployer le modèle sur sa machine, si elle est suffisamment puissante et le modèle suffisamment compact.

### Les Chatbots en ligne

![](images/modeles-de-chatbots.jpg)

Si l’on connaît tous ChatGPT d’OpenAI, il existe aussi d’autres modèles que l’on peut interroger en ligne :

- Claude d’Anthropic
- Le Chat de MistralAI (gratuit)
- Gemini de Google
- Bing Chat de Microsoft (gratuit)
- HuggingChat de HuggingFace (gratuit)

### Les IAG intégrées

Il existe également des IAGs permettant d’aider à la rédaction, notamment la génération de code informatique, ce qui permet d’accélérer le temps de saisie. On citera :

- Gemini intégré à Google Colab
- Codeium pour VS Code
- Github Copilot pour VS Code (payant)
- Amazon CodeWhisperer (payant)
- …

## 4. Les risques et les bonnes pratiques

Les IAG sont devenues incontournables, y compris au sein des formations. Cependant, elles ne sont pas sans risques, comme nous le verrons ci-dessous. C’est pourquoi nous vous proposons quelques bonnes pratiques à intégrer.

Commençons tout d’abord par les risques auxquels vous vous exposez en tant qu’élève en formation. Utiliser un outil comme ChatGPT ou Gemini dès le début de la formation, alors que vous ne maîtrisez pas encore Python ou SQL, vous donnera l’impression de savoir faire, sans que cela soit réellement le cas. On ne peut pas mémoriser un principe que l’on n’a pas exploré soi-même, en faisant des erreurs et des recherches pour comprendre chaque concept.

À la fin de la formation, vous serez certainement amené à participer à des tests techniques, et ces derniers ne vous donneront pas accès à ChatGPT : seul face aux problèmes, vous n’aurez pas acquis les bons réflexes, et cela révélera votre manque d’expérience, ce qui sera rédhibitoire pour votre potentiel employeur.

Plus tard, en entreprise, il est très probable que vous n’ayez pas accès à ChatGPT, car ces outils imposent généralement un échange avec le serveur d’OpenAI, ce qui pose des problèmes de confidentialité de données : en effet, certaines entreprises manipulent des données sensibles (financières, personnelles, médicales…) qu’il est inconcevable de voir stockées dans les serveurs d’une autre entreprise, ce qui impose généralement d’avoir recours à des modèles locaux très gourmands en termes de ressources. Que ferez-vous alors si vous ne savez pas comment trouver l’information autrement ?

C’est pour cela qu’une bonne pratique consiste à travailler en deux étapes :

- Les premiers mois, bannissez les IAG de votre démarche d’apprentissage. Les avantages que vous en tirerez seront illusoires et ne vous donneront qu’un avantage à court terme (vous irez plus vite que les autres, mais vous n’apprendrez pas vraiment à faire par vous-mêmes)
- Par la suite, lorsque vous maîtriserez les bases de l’algorithmique et des requêtes SQL, vous pourrez poser des questions à ChatGPT en cas d’impasse.

N’oubliez pas que lors du passage de la certification RNCP, vous ne pourrez pas compter sur une IAG, son utilisation étant proscrite !

## 5. Atelier LLMs

### Utiliser ChatGPT

Supposons que l’on vous propose l’exercice suivant :

> Écrivez un programme qui permette de calculer le carré des entiers entre 0 et 1000, tous deux inclus, lorsqu’ils sont divisibles par 2 ou par 3, mais pas par 5.

Une solution « simple » consisterait à demander directement à ChatGPT, en recopiant la consigne. On obtient alors, par exemple, le code suivant :

```python
for i in range(1001):
    if (i % 2 == 0 or i % 3 == 0) and i % 5 != 0:
        print(f"Le carré de {i} est {i**2}")
```

Cela fonctionne et répond effectivement à la consigne. Mais qu’aurez-vous appris de cette façon ? A priori, rien. Vous aurez laissé faire l’IA à votre place, un peu comme si vous appeliez un pâtissier professionnel pour vous remplacer lors d’un atelier où l’on vous apprend à faire un gâteau. Pourquoi payer un atelier si vous laissez faire un autre et n’apprenez rien vous-même ?

En effet, cette formation s’appuie beaucoup sur la pratique, c’est-à-dire que vous serez amené à apprendre beaucoup de vos erreurs et de vos blocages.

Mais alors, cela signifie-t-il qu’il faut s’interdire l’utilisation de ces outils ? Bien sûr que non : il faut cependant les utiliser intelligemment, comme des copilotes qui vous guident, vous expliquent certains concepts, et vous aident à aller plus vite.

Reprenons notre exemple. Pour répondre à la question, il faut découper le problème en plusieurs étapes :

1. Savoir comment obtenir la liste des carrés de plusieurs entiers successifs.
2. S’assurer que chaque entier répond aux conditions imposées.
3. Modéliser l’algorithme.
4. Écrire le programme demandé.

On voit que ce simple problème se décompose en quatre tâches. Nous avons déjà fait une première étape, primordiale en programmation (et pour la compréhension du processus), et nous n’avions pas besoin de ChatGPT pour cela.

Mais si tel avait été le cas ? Si nous n’avions pas trouvé la méthode nous amenant vers la réponse ? Nous aurions pu faire appel à ChatGPT de façon plus générique, par exemple avec le prompt suivant :

```text
Indique-moi les étapes permettant de résoudre le problème suivant : Écrivez un programme qui permette de calculer le carré des entiers entre 0 et 1000, tous deux inclus, lorsqu’ils sont divisibles par 2 ou par 3, mais pas par 5. Ne me donne pas de code.
```

ChatGPT nous proposerait alors une réponse comme celle-ci :

```text
Pour résoudre ce problème, voici les étapes à suivre :

**Définir l'intervalle des entiers** :
   - Considérez tous les entiers de 0 à 1000, inclus.

**Identifier les critères de filtrage** :
   - Les entiers doivent être divisibles par 2 ou par 3, mais pas par 5.

**Parcourir les entiers** :
   - Parcourez chaque entier de 0 à 1000 en vérifiant s'il répond aux critères définis.

**Appliquer les conditions** :
   - Pour chaque entier, vérifiez s'il est divisible par 2 ou par 3.
   - Vérifiez ensuite que cet entier n'est pas divisible par 5.

**Calculer le carré** :
   - Si un entier remplit les conditions, calculez son carré.

**Afficher ou stocker les résultats** :
   - Affichez ou stockez le résultat du carré de chaque entier qui répond aux critères.

En suivant ces étapes, vous serez en mesure de construire un programme pour résoudre ce problème.
```

Voilà qui est beaucoup plus constructif, non ? Avec cette base de départ très détaillée, vous devriez être en mesure de répondre à la question.

Si vous bloquez sur une étape, vous pouvez alors chercher la réponse, soit en ligne, soit via ChatGPT. Par exemple, si vous n’avez pas la moindre idée du code permettant de savoir si un nombre est divisible par un autre, vous pouvez une fois encore consulter un site (w3school, par exemple) ou demander à ChatGPT :

```text
Explique-moi comment, en Python, vérifier qu'un nombre est divisible par un autre.
```

ChatGPT vous proposera alors un véritable cours générique sur ce concept, code à l’appui, sans vous donner directement la réponse concernant la division par 2, 3 ou 5. Vous pourrez à votre tour intégrer cette connaissance à votre algorithme.

En procédant ainsi, vous ne resterez pas bloqué de façon démotivante, et vous apprendrez bien mieux les concepts.

De même, lorsque vous tomberez sur une solution différente de la vôtre, mais qui fonctionne correctement, n’hésitez pas à demander à ChatGPT de vous expliquer le code en question : vous serez alors à même de vérifier si cette démarche est efficace, voire en quoi elle est meilleure ou non que la vôtre.

Enfin, ne suivez pas aveuglément les réponses données par un LLM, car leur défaut principal est ce que l’on appelle une « hallucination » : c’est une réponse grammaticalement correcte et qui semble à première vue correcte, mais qui est fausse. L’un des exemples fameux des premières versions de ChatGPT était qu’à la question « Qu’est-ce qui est plus lourd entre un œuf de poule et un œuf de vache ? », il répondait l’œuf de vache, car la vache est plus grosse que la poule…

### Tour d'horizon de Gemini

![](images/logo-gemini.png)

Gemini est le LLM de Google, qui a été intégré à Google Colab.

#### Gemini en mode code

Lorsque vous ouvrez une cellule de code, vous verrez apparaître ce message :

![](images/message-gemini.png)

Il vous suffit de cliquer sur « générer » pour activer Gemini. Dès lors, quand vous entrerez du code, l’IA vous proposera une suite « logique » (dans le sens statistique du terme), qui vous simplifiera le codage. Mais cela ne va pas sans risque, comme nous l’avons vu précédemment.

Pour activer Gemini, il suffit de cliquer sur « générer » pour faire apparaître une nouvelle cellule au-dessus de la cellule de code. On peut alors y entrer un prompt pour obtenir un code Python directement. Cependant, cette IA ne génère que du code : vous ne pourrez pas lui demander de vous expliquer les étapes de raisonnement, contrairement à ChatGPT. Vous ne pourrez obtenir que des commentaires, mais cela ne répondra pas forcément à toutes vos questions…

C’est un outil puissant et intéressant, comme les autres « copilotes », mais qu’il vaut mieux réserver à des utilisateurs aguerris, capables notamment de déceler un éventuel problème.

Prenons un exemple absurde : on cherche à afficher la racine carrée des nombres de -1000 à 0. Chacun sait qu’un nombre négatif n’a pas de racine carrée. Mais, en entrant ce prompt dans Gemini, on obtient un code comme celui-là :

```python
import cmath

for i in range(-1000, 1):
  print(cmath.sqrt(i))
```

Si l’on ne sait pas que cmath est la bibliothèque Python gérant les nombres complexes, on ne peut pas comprendre le code. Et se pose alors la question de savoir si l’on accepte la notation √-2 qui n’a pas de sens en mathématiques !

On le voit, la solution est proposée de façon « brute », sans contexte, et peut amener à des résultats erronés qui peuvent planter le programme, en retournant par exemple des nombres complexes (sous la forme 1+0j au lieu de 1 !).

#### Gemini en mode Chat

En passant par la console Gemini en haut à droite, on obtiendra des résultats comparables à ceux de ChatGPT, avec une mise en contexte plus précise qui pourra éviter certaines erreurs.

On pourra notamment lui demander de nous expliquer du code, ou de nous donner les étapes permettant de résoudre un problème ou un morceau de code (« Comment déterminer qu’un nombre est divisible par un autre », par exemple).

Il est donc préférable de passer par cette méthode afin de ne pas tomber dans le simple copier/coller qui ne pourra que vous être préjudiciable sur le long terme. Vous pourrez l’utiliser de la même façon que ChatGPT, comme nous l’avons vu précédemment (avec parcimonie, une fois encore !).

#### Désactiver Gemini

Pour désactiver Gemini dans Colab, il suffit de cliquer sur l’icône en forme de rouage en haut à droite de l’écran, sélectionner la section « Assistance IA », et cocher la case « Masquer les fonctionnalités d’IA générative ».

## Quiz

{% capture quiz_data %}
[{"question": "Les LLMs sont une sous-catégorie du Deep Learning.", "options": ["Vrai", "Faux"], "correct": 0}, {"question": "ChatGPT est le premier modèle de LLM créé.", "options": ["Vrai", "Faux"], "correct": 1}, {"question": "Sur quelle technique s'appuient les IAG ?", "options": ["L'algorithmique classique", "Les réseaux de neurones", "Des modèles statistiques"], "correct": 1}, {"question": "À quel(s) domaine(s) de l'IA appartiennent les LLMs ?", "options": ["Le machine learning", "Le Deep Learning", "Les IAG"], "correct": [0, 1, 2]}, {"question": "Pour quelle raison les entreprises bloquent-elles parfois l'accès à des chatbots comme ChatGPT ?", "options": ["Parce qu'ils produisent du code de mauvaise qualité", "Parce qu'ils rendent les programmeurs fainéants", "Parce que cela pose des problèmes de confidentialité"], "correct": 2}, {"question": "Qu'est-ce que peut faire ChatGPT ?", "options": ["Produire du code sans erreur", "Corriger du code", "Expliquer du code"], "correct": [1, 2]}]
{% endcapture %}
{% include quiz.html data=quiz_data %}
