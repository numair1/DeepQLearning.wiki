* ER_DQN.py - Contains code for the simulation and to train the DQN. 
    * class FOMS - Defines the simulation environment. Has the following methods.  
        * get_reward(self,state,action): Takes a state and an input as an action and returns a numeric reward.
        * get_next_state(self,current_state,action): Given the current state and an action, get the next state. If current state == 0, means we are the at the first state and it is produced as specified in the paper.
        * get_action(): Used in the epsilon greedy aspect of the training. If called, picks an action 1 or 0 from a binomial distribution with p=0.5.
    * class experience_replay - Constructions the experience buffer to store replay memories. Each experience is defined by the list [state,action,reward,new state]. Contains the following methods. 
        * add(self,experience): Adds a new experience to the buffer. First does a check if the buffer size hasn't exceeded the specified buffer size. If it hasn't then the experience is simply added to the buffer. If the size is exceeded, then the most recent *buffer_size* memories are kept.
        * sample(self,size) - Samples a specified size of buffer memories.
        * size() - Returns the current size of the buffer.
    * class Qnetwork - Defines the actual Network utilized to train the agent.
        *   
