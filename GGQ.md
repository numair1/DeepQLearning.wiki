This code contains all the files used to train an agent in the simulation defined in Prof. Ashkan's paper. The same methodology defined in the 2014 Atari Deep reinforcement Learning paper is utilized. The following files are contained in this folder.
* simulation.py - Contains the simulation defined. Has the following methods.
    * def get_first_state(self): Returns tuple of [NAT, D, A1c, BP, Weight],C_t at beginning of trajectory. The initialization of the A1c level can be played around with by changing the A1c_0 line. 
    * get_next_state(self,prev_state,action): Based on the previous state and action, the next state is return. This methods utilizes the following helper methods. Each of these is detailed later below. 
        * get_bp_t
        * get_w_t
        * get_c_t
        * get_d_t
        * get_A1c

        **Important:** Since when NAT is 4, augment is not an option, this method produced the exact same output for action 1 or 0 when NAT==4.
    * def get_custom_first_state(self,starting_NAT, starting_D,starting_A1c_cat): Return tuple based on custom specifications of NAT,D,cat.A1c. Used for the purpose of evaluating the DQN. 
    * def is_next_action_deterministic(self,state): Returns a boolean value specifying if the next action is a deterministic action or needs to be decided by the network. Based on simulation model defined in paper.
    * def get_next_deterministic_action(self,state): Returns 1 or 0 based on what the next deterministic action needs to be. 
    * def get_bp_t(self,prev_bp,eps): Returns bp_t based on prev_bp.
    * def get_w_t(self,prev_w,eps): Returns bp_t based on prev_w.
    * def get_c_t(self,prev_A1c,prev_NAT): Returns 1 or 0 for the death indicator at time t.
    * def get_d_t(self,action,prev_NAT): Returns 1 or 0 indicating discontinuation of treatment at time t.
    * def get_A1c(self,prev_state,action,d_t,eps): Returns A1c level at time t.
  	
	