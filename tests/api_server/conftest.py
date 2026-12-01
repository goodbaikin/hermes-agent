"""api_server test fixtures.

``SessionDB.append_message`` lazily imports ``agent.conversation_loop`` → ``agent.process_bootstrap`` →
``hermes_bootstrap``, whose PM dependency activation reads the real install root's manifest. Inside a
test that read trips the real-home guard, so import it once here, during collection.
"""

import hermes_bootstrap
