"""A Showdown bot: IS-MCTS over determinized worlds with oak's search
(safari's run.py, search.py and bayes_nash.py on oak.showdown).

    python -m oak.bot --websocket-uri wss://sim3.psim.us/showdown/websocket \
        --ps-username NAME --bot-mode search_ladder --format gen1ou \
        --teams TEAMS --predictor-teams ~/teams1500 --eval NET --budget 1000ms
"""
