# coding=utf-8
# Copyright 2022 The Reincarnating RL Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Runner for launching reincarnating RL experiments."""

import copy
import os
import sys
import time
import jax.numpy as jnp

from absl import logging
from dopamine.discrete_domains import checkpointer
from dopamine.discrete_domains import iteration_statistics
from dopamine.discrete_domains import run_experiment
from dopamine.metrics import statistics_instance
import gin
import numpy as onp
from reincarnating_rl import atari_scores
from reincarnating_rl import checkpoint_helpers
import tensorflow as tf
from dopamine.replay_memory import circular_replay_buffer


@gin.configurable
def get_all_checkpoint_numbers(base_directory,
                               sentinel_file_identifier='checkpoint'):
  """Returns the version numbers of all the saved checkpoints."""

  sentinel = 'sentinel_{}_complete.*'.format(sentinel_file_identifier)
  glob = os.path.join(base_directory, sentinel)

  def extract_iteration(x):
    return int(x[x.rfind('.') + 1:])

  try:
    checkpoint_files = tf.io.gfile.glob(glob)
  except tf.errors.NotFoundError:
    logging.info('Could not find any checkpoint file')
    return [-1]
  try:
    iterations = sorted([extract_iteration(x) for x in checkpoint_files],
                        reverse=True)
    return iterations
  except ValueError:
    logging.info('Could not extract any checkpoint versions')
    return [-1]


@gin.configurable
class RunnerWithTeacher(run_experiment.Runner):
  """Object that handles running Dopamine experiments for persistence agents."""

  def __init__(self,
               base_dir,
               create_agent_fn,
               create_teacher_agent_fn,
               teacher_checkpoint_dir,
               num_pretraining_steps=100000,
               teacher_steps=0,
               num_pretraining_iterations=1,
               teacher_checkpoint_number=None,
               evaluate_teacher=False,
               checkpoint_file_prefix='ckpt',
               teacher_checkpoint_file_prefix='ckpt',
               is_logger_enabled=True,
               is_save_checkpoints=True,
               save_checkpoints_interval=1):

    super().__init__(
        base_dir,
        create_agent_fn,
        checkpoint_file_prefix=checkpoint_file_prefix)
    logging.info('\t Base directory: %s', base_dir)
    logging.info('\t Teacher checkpoint directory: %s', teacher_checkpoint_dir)
    logging.info('\t Num distillation iterations: %d',
                 num_pretraining_iterations)
    logging.info('\t num_pretraining_steps: %d', num_pretraining_steps)
    logging.info('\t teacher_steps: %d', teacher_steps)
    self._teacher_checkpoint_dir = teacher_checkpoint_dir
    self._teacher_agent = create_teacher_agent_fn(
        self._environment, summary_writer=None)
    self._initialize_agent(self._teacher_agent, teacher_checkpoint_file_prefix,
                           teacher_checkpoint_number)
    if self._agent.load_teacher_checkpoint:
      # To be used for ReloadedDQNAgent.
      logging.info('Loading checkpoint for base agent: %d', teacher_steps)
      self._initialize_agent(self._agent, teacher_checkpoint_file_prefix,
                             teacher_checkpoint_number)
    self._agent.set_teacher(self._teacher_agent, teacher_steps)
    self._num_pretraining_iterations = num_pretraining_iterations
    self._num_pretraining_steps = num_pretraining_steps
    self.teacher_steps = teacher_steps
    self._evaluate_teacher = evaluate_teacher
    # Score of a random agent.
    game_name = gin.query_parameter('create_atari_environment.game_name')
    self._random_score = atari_scores.RANDOM_SCORES[game_name]
    self._teacher_score = atari_scores.TEACHER_SCORES[game_name]
    self._is_save_checkpoints = is_save_checkpoints
    self._is_logger_enabled = is_logger_enabled
    self._save_checkpoints_interval = save_checkpoints_interval

  def _initialize_checkpointer_and_maybe_resume(self, checkpoint_file_prefix):
    """Reloads the latest checkpoint if it exists."""
    self._checkpointer = checkpointer.Checkpointer(self._checkpoint_dir,
                                                   checkpoint_file_prefix)
    self._start_iteration = 0
    # Check if checkpoint exists. Note that the existence of checkpoint 0 means
    # that we have finished iteration 0 (so we will start from iteration 1).
    # List of all checkpoints sorted from latest to oldest checkpoint.
    checkpoint_versions = get_all_checkpoint_numbers(self._checkpoint_dir)
    for checkpoint_version in checkpoint_versions:
      if checkpoint_version >= 0:
        experiment_data = self._checkpointer.load_checkpoint(checkpoint_version)
        if self._agent.unbundle(self._checkpoint_dir, checkpoint_version,
                                experiment_data):
          if experiment_data is not None:
            if ('logs' in experiment_data) and ('current_iteration'
                                                in experiment_data):
              self._logger.data = experiment_data['logs']
              self._start_iteration = experiment_data['current_iteration'] + 1
            else:
              logging.info(
                  'logs or current iteration not found for checkpoint %d',
                  checkpoint_version)
              continue
          logging.info('Reloaded checkpoint and will start from iteration %d',
                       self._start_iteration)
          return
        else:
          logging.info('Could not reload checkpoint %d', checkpoint_version)

  def _set_teacher_as_agent(self):
    self._current_agent = copy.copy(self._agent)
    self._agent = self._teacher_agent

  def _reset_agent(self):
    self._agent = self._current_agent

  def _initialize_agent(self,
                        agent,
                        checkpoint_file_prefix,
                        checkpoint_number=None):
    if not self._teacher_checkpoint_dir:
      logging.info(
          'No checkpoint directory passed for teacher agent. Using a randomly '
          'initialized teacher. Use this functionality only for testing.')
      return
    teacher_checkpointer = checkpointer.Checkpointer(
        self._teacher_checkpoint_dir, checkpoint_file_prefix)
    # Check if checkpoint exists. Note that the existence of checkpoint 0 means
    # that we have finished iteration 0 (so we will start from iteration 1).
    latest_checkpoint_number = checkpointer.get_latest_checkpoint_number(
        self._teacher_checkpoint_dir)
    if checkpoint_number is None:
      checkpoint_number = latest_checkpoint_number
    assert checkpoint_number <= latest_checkpoint_number, (
        f"checkpoint_number {checkpoint_number} doesn't exist")
    if checkpoint_number >= 0:
      agent_name = agent.__class__.__name__
      if 'tf' in checkpoint_file_prefix:
        if 'DQN' in agent_name:  # DQN Agent
          experiment_data = checkpoint_helpers.create_dqn_checkpoint_data(
              self._teacher_checkpoint_dir, checkpoint_file_prefix,
              checkpoint_number)
        else:
          raise ValueError(f'Cannot load tf checkpoint for {agent_name}')
      else:
        experiment_data = teacher_checkpointer.load_checkpoint(
            checkpoint_number)
      agent.reload_checkpoint(experiment_data)
      logging.info('Reloaded %s agent with checkpoint at iteration %d',
                   agent_name, experiment_data['current_iteration'])
      if agent.load_replay:
        try:
          agent.reload_replay_buffer(self._teacher_checkpoint_dir,
                                     checkpoint_number)
          logging.info(
              'Reloaded %s agent replay corresponding to checkpoint'
              ' %d', agent.__class__.__name__, checkpoint_number)
        except tf.errors.NotFoundError:
          replay_dir = os.path.join(
              os.path.dirname(self._teacher_checkpoint_dir), 'replay_logs')
          # Every checkpoint stores 1M transitions = 4M frames
          agent.reload_replay_buffer(replay_dir, (checkpoint_number + 1) // 4)
    else:
      logging.warning('Pass checkpoint number is less than 0.')

  def _run_teacher_evaluation(self):
    """Runs one iteration of teacher agent/environment interaction."""
    statistics = iteration_statistics.IterationStatistics()
    logging.info('Starting teacher evaluation at iteration 0.')
    self._set_teacher_as_agent()
    num_episodes_eval, self._teacher_score = self._run_eval_phase(statistics)
    self._reset_agent()
    self._save_teacher_tensorboard_summaries(num_episodes_eval,
                                             self._teacher_score)
    return statistics.data_lists

  def _save_teacher_tensorboard_summaries(self, num_episodes_eval,
                                          average_reward_eval):
    """Save teacher statistics as tensorboard summaries."""

    if self._sess is None:
      with self._summary_writer.as_default():
        tf.summary.scalar('Eval/Teacher/NumEpisodes', num_episodes_eval, step=0)
        tf.summary.scalar(
            'Eval/Teacher/AverageReturns', average_reward_eval, step=0)
      self._summary_writer.flush()
    else:
      summary = tf.compat.v1.Summary(value=[
          tf.compat.v1.Summary.Value(
              tag='Eval/Teacher/NumEpisodes', simple_value=num_episodes_eval),
          tf.compat.v1.Summary.Value(
              tag='Eval/Teacher/AverageReturns',
              simple_value=average_reward_eval)
      ])
      self._summary_writer.add_summary(summary, 0)  # Iteration 0
      if self._has_collector_dispatcher:
        self._collector_dispatcher.write([
            statistics_instance.StatisticsInstance('Eval/Teacher/NumEpisodes',
                                                   num_episodes_eval, 0),
            statistics_instance.StatisticsInstance(
                'Eval/Teacher/AverageReturns', average_reward_eval, 0)
        ])

  def _record_score(self, iteration, statistics):
    # Performance of agent as a fraction of teacher performance.
    score = onp.mean(statistics['eval_episode_returns'])
    self.normalized_score = ((score - self._random_score) /
                             (self._teacher_score - self._random_score + 1e-8))
    if self._sess is None:
      tf.summary.scalar(
          'Eval/Normalized_Score', self.normalized_score, step=iteration)
      self._summary_writer.flush()
    else:
      summary = tf.compat.v1.Summary(value=[
          tf.compat.v1.Summary.Value(
              tag='Eval/Normalized_Score', simple_value=self.normalized_score),
      ])
      self._summary_writer.add_summary(summary, iteration)
      if self._has_collector_dispatcher:
        self._collector_dispatcher.write([
            statistics_instance.StatisticsInstance('Eval/Normalized_Score',
                                                   self.normalized_score,
                                                   iteration)
        ])

  def _run_one_iteration(self, iteration):
    statistics = super()._run_one_iteration(iteration)
    self._record_score(iteration, statistics)
    if self._has_collector_dispatcher:
      self._collector_dispatcher.flush()
    return statistics

  def run_experiment(self):
    """Runs a full experiment, spread over multiple iterations."""
    if self._evaluate_teacher:
      self._run_teacher_evaluation()

    total_iterations = self._num_iterations + self._num_pretraining_iterations
    if total_iterations <= self._start_iteration:
      logging.warning('num_iterations (%d) < start_iteration(%d)',
                      self._num_iterations, self._start_iteration)
      return

    original_training_steps = self._training_steps
    for iteration in range(self._start_iteration, total_iterations):
      if iteration < self._num_pretraining_iterations:
        self._agent.set_phase(persistence=True)
        self._training_steps = self._num_pretraining_steps
        logging.info('Persistence iteration %d', iteration)
      elif iteration == self._num_pretraining_iterations:
        self._agent.set_phase(persistence=False)
        self._training_steps = original_training_steps
        logging.info('Beginning training at iteration %d', iteration)
      statistics = self._run_one_iteration(iteration)
      self._agent.record_score(self.normalized_score)
      if self._is_logger_enabled or iteration % self._save_checkpoints_interval == 0:
        self._log_experiment(iteration, statistics)
      if self._is_save_checkpoints or iteration % self._save_checkpoints_interval == 0:
        self._checkpoint_experiment(iteration)
    if self._summary_writer is not None:
      self._summary_writer.flush()
    if self._has_collector_dispatcher:
      self._collector_dispatcher.close()


@gin.configurable
class ReincarnationRunner(RunnerWithTeacher):
  """Reincarnation Runner with offline pretraining."""

  def __init__(self,
               base_dir,
               create_agent_fn,
               create_teacher_agent_fn,
               teacher_checkpoint_dir,
               teacher_checkpoint_number=None,
               teacher_checkpoint_file_prefix='ckpt',
               use_offline_samples_only=False,
               new_teacher_replay_capacity=100000,):
    super().__init__(
        base_dir,
        create_agent_fn,
        create_teacher_agent_fn,
        teacher_checkpoint_dir,
        teacher_checkpoint_file_prefix=teacher_checkpoint_file_prefix,
        teacher_checkpoint_number=teacher_checkpoint_number)
    logging.info('\t use_offline_samples_only: %s', use_offline_samples_only)
    self.use_offline_samples_only = use_offline_samples_only
    self._agent.use_offline_samples_only = use_offline_samples_only
    self._new_teacher_replay_capacity = new_teacher_replay_capacity

  def generate_new_teacher_replay(self, num_steps=1000000, copy_from_teacher=True):
    # === 1. 初始化 Buffer (代码不变) ===
    logging.info('Initializing New Teacher Replay Buffer...')
    batch_size = getattr(self._agent, 'batch_size', 32)
    gamma = getattr(self._agent, 'gamma', 0.99)
    update_horizon = getattr(self._agent, 'update_horizon', 1)
    
    obs_dtype = self._agent.observation_dtype
    if hasattr(obs_dtype, 'as_numpy_dtype'):
        obs_dtype = obs_dtype.as_numpy_dtype

    self._agent._teacher_replay = circular_replay_buffer.OutOfGraphReplayBuffer(
      observation_shape=self._agent.observation_shape,
      stack_size=self._agent.stack_size,
      replay_capacity=250000, # 
      batch_size=batch_size,
      update_horizon=update_horizon,
      gamma=gamma,
      observation_dtype=obs_dtype
    )

    # === 2. 尝试从 Teacher 拷贝 ===
    if copy_from_teacher:
        # 检查 Teacher 是否有 Buffer 且不为空
        if (hasattr(self._agent.teacher_agent, '_replay') and 
            self._agent.teacher_agent._replay is not None and 
            self._agent.teacher_agent._replay.add_count > 0):
            
            try:
                self.copy_last_n_steps_from_teacher(num_steps)
                return  # <--- 拷贝成功，直接返回，不再跑环境
            except Exception as e:
                logging.error(f'Failed to copy from teacher buffer: {e}')
                logging.info('Falling back to generating data from environment...')
        else:
             logging.warning('Teacher has no replay buffer. Falling back to environment generation.')
    
    # === 3. (回退方案) 从环境生成 (之前的逻辑) ===    # 确保 Teacher 处于 Eval 模式 (只输出最优动作)
    original_eval_mode = self._agent.teacher_agent.eval_mode
    self._agent.teacher_agent.eval_mode = True
    
    # === 修改 1: Reset 后的 observation 处理 ===
    observation = self._environment.reset()
    # 如果是 (84, 84, 1)，压缩成 (84, 84)
    if observation.shape == (84, 84, 1):
        observation = onp.squeeze(observation, axis=-1)
    
    # 如果 Teacher 有内部状态 (如 LSTM hidden state)，也需要重置
    if hasattr(self._agent.teacher_agent, '_reset_state'):
        self._agent.teacher_agent._reset_state()
        self._agent.teacher_agent._record_observation(observation)
        
    # === 4. 循环跑数据 ===
    for step in range(num_steps):
        action = self._agent.teacher_agent.step(reward=0, observation=observation)
        
        # 环境执行
        next_observation, reward, is_terminal, _ = self._environment.step(action)
        
        # === 修改 2: Step 后的 next_observation 处理 ===
        if next_observation.shape == (84, 84, 1):
            next_observation_for_buffer = onp.squeeze(next_observation, axis=-1)
        else:
            next_observation_for_buffer = next_observation

        # === 写入 Buffer (使用压缩后的数据) ===
        self._agent._teacher_replay.add(
            observation,  # 这里的 observation 已经是上一轮循环或者 reset 压缩过的了
            action,
            reward,
            is_terminal
        )
        
        # 更新状态
        observation = next_observation_for_buffer
        
        if is_terminal:
            # === 修改 3: Terminal Reset 后的处理 ===
            observation = self._environment.reset()
            if observation.shape == (84, 84, 1):
                observation = onp.squeeze(observation, axis=-1)

            if hasattr(self._agent.teacher_agent, '_reset_state'):
                self._agent.teacher_agent._reset_state()
                self._agent.teacher_agent._record_observation(observation)
                
        if step % 10000 == 0:
            logging.info(f'Generated {step}/{num_steps} teacher steps...')

    # 恢复 Teacher 状态
    self._agent.teacher_agent.eval_mode = original_eval_mode
    logging.info('Teacher Replay Buffer populated successfully.')
    
  def copy_last_n_steps_from_teacher(self, num_steps=100000):
    """从 Teacher 的 Buffer 中拷贝最后 N 步数据到 New Teacher Replay"""
    logging.info(f'Copying last {num_steps} steps from Teacher Replay Buffer...')

    # 1. 获取 Source (Teacher) 和 Target (New) Buffer
    # 注意：确保 teacher_agent 已经加载了 buffer (load_replay=True)
    source_buffer = self._agent.teacher_agent._replay
    target_buffer = self._agent._teacher_replay

    # 2. 检查源数据量是否足够
    # Dopamine buffer 的实际存储量是 min(add_count, capacity)
    total_available = min(source_buffer.add_count, source_buffer._replay_capacity)
    
    if total_available < num_steps:
        logging.warning(f'Teacher only has {total_available} steps, copying all of them.')
        num_steps = total_available

    if num_steps <= 0:
        logging.warning('No steps to copy.')
        return

    # 3. 计算起始的逻辑索引 (Logical Index)
    # add_count 是一个累加计数器（一直增加），我们取最后 num_steps 个
    start_logical_idx = source_buffer.add_count - num_steps
    end_logical_idx = source_buffer.add_count

    # 4. 循环拷贝
    # 虽然 Python 循环有点慢，但拷贝 10w 条数据通常只需要几秒钟，
    # 相比于重新跑环境 (需要 forward pass) 还是快得多的。
    for i in range(start_logical_idx, end_logical_idx):
        # 计算在循环数组中的物理索引 (Physical Index)
        physical_idx = i % source_buffer._replay_capacity

        # 直接读取底层存储 (_store)
        # 注意：Dopamine 将数据存在 _store 字典中
        # 读取出来的 obs 已经是 (84, 84) 格式，不需要 squeeze，可以直接 add
        obs = source_buffer._store['observation'][physical_idx]
        action = source_buffer._store['action'][physical_idx]
        reward = source_buffer._store['reward'][physical_idx]
        terminal = source_buffer._store['terminal'][physical_idx]

        # 写入新 Buffer
        # 使用 add 方法会自动处理 cursor 移动和 add_count 增加
        target_buffer.add(obs, action, reward, terminal)
        
        if (i - start_logical_idx) % (num_steps/5) == 0:
            logging.info(f'Copied {i - start_logical_idx}/{num_steps} steps...')

    logging.info('Successfully copied transition data.')
  def _run_pretrain_phase(self):
    """Run pre-training phase."""
    self._agent.eval_mode = False
    start_time = time.time()

    for i in range(self._training_steps):
      if i % 100 == 0:
        # We use sys.stdout.write instead of logging so as to flush frequently
        # without generating a line break.
        sys.stdout.write('Training step: {}/{}\r'.format(
            i, self._training_steps))
        sys.stdout.flush()
      self._agent._train_step()  # pylint: disable=protected-access

    time_delta = time.time() - start_time
    average_steps_per_second = self._training_steps / time_delta
    logging.info('Average training steps per second: %.2f',
                 average_steps_per_second)
    # Return dummy values to be logged.
    return 0, 0, average_steps_per_second

  def _run_train_phase(self, statistics):
    if self._offline_pretraining or self.use_offline_samples_only:
      return self._run_pretrain_phase()
    return super()._run_train_phase(statistics)

  def run_experiment(self):
    """Runs a full experiment, spread over multiple iterations."""
    if self._evaluate_teacher:
      self._run_teacher_evaluation()
    self._offline_pretraining = False

    total_iterations = (
        self._num_iterations + self._num_pretraining_iterations + 1)
    if total_iterations <= self._start_iteration:
      logging.warning('num_iterations (%d) < start_iteration(%d)',
                      self._num_iterations, self._start_iteration)
      return
    
    use_new_teacher_replay = getattr(self._agent, 'use_new_teacher_replay', False)
    if use_new_teacher_replay:
      self.generate_new_teacher_replay(num_steps=self._new_teacher_replay_capacity)

    original_training_steps = self._training_steps
    for iteration in range(self._start_iteration, total_iterations):
      if iteration < self._num_pretraining_iterations + 1:
        self._agent.set_phase(persistence=True)
        if iteration == 0:
          self._training_steps = self.teacher_steps
          logging.info('Data collection iteration 0: Steps %d',
                       self.teacher_steps)
          if self.teacher_steps <= 0:
            continue
        else:
          self._offline_pretraining = True
          self._training_steps = self._num_pretraining_steps
          logging.info('Offline pretraining iteration %d: Steps %d', iteration,
                       self._num_pretraining_steps)
      else:
        if iteration == self._num_pretraining_iterations + 1:
          self._agent.set_phase(persistence=False)
        self._offline_pretraining = False
        logging.info('Beginning training at iteration %d', iteration)
        self._training_steps = original_training_steps
      statistics = self._run_one_iteration(iteration)
      self._agent.record_score(self.normalized_score)
      if self._is_logger_enabled or iteration % self._save_checkpoints_interval == 0:
        self._log_experiment(iteration, statistics)
      if self._is_save_checkpoints or iteration % self._save_checkpoints_interval == 0:
        self._checkpoint_experiment(iteration)
    self._summary_writer.flush()
    if self._has_collector_dispatcher:
      self._collector_dispatcher.close()
