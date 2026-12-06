"""Независимые проверки динамики, постановки и числовых режимов."""
from pathlib import Path
import tempfile
import unittest

import gymnasium as gym
import numpy as np
import torch

from dt_course.data import SequenceSampler, collect_dataset, split_episodes
from dt_course.envs import make_env
from dt_course.evaluate import evaluate
from dt_course.pendulum import TORQUES, step_equations, teacher_action, teacher_grid, view
from dt_course.train import initialize, train


class FinalStudyTests(unittest.TestCase):
    def setUp(self):
        initialize(17,1)

    def test_teacher_model_matches_gymnasium(self):
        env=gym.make('Pendulum-v1')
        env.reset(seed=27)
        rng=np.random.default_rng(9158)
        for _ in range(60):
            theta,speed=rng.uniform(-np.pi,np.pi),rng.uniform(-8,8)
            torque=float(rng.choice(TORQUES))
            env.unwrapped.state=np.array([theta,speed],dtype=np.float64)
            obs,reward,_,_,_=env.step(np.array([torque],dtype=np.float32))
            nt,nv,r=step_equations(theta,speed,torque)
            np.testing.assert_allclose([np.cos(nt),np.sin(nt),nv],obs,rtol=0,atol=5e-7)
            # Gymnasium receives a float32 torque and rounds its squared cost.
            self.assertAlmostEqual(float(r),reward,delta=2e-7)
        env.close()
        self.assertLess(teacher_grid()[1],1e-3)

    def test_full_and_angle_views_keep_dynamics_rewards_and_episode_length(self):
        full=make_env('pendulum_full');angle=make_env('pendulum_angle')
        a,_=full.reset(seed=22);b,_=angle.reset(seed=22)
        np.testing.assert_equal(view(a,True),b)
        self.assertNotEqual(a[2],0.0)
        for t in range(200):
            action=teacher_action(a)
            a,r,term,trunc,_=full.step(action)
            b,s,other_term,other_trunc,_=angle.step(action)
            np.testing.assert_equal(view(a,True),b)
            self.assertEqual((r,term,trunc),(s,other_term,other_trunc))
            self.assertEqual(trunc,t==199)
        full.close();angle.close()

    def test_paired_context_changes_only_input_window(self):
        data=collect_dataset('pendulum_full',8,9239)
        a,_=split_episodes(data,8115)
        b=[{**x,'states':view(x['states'],True)} for x in a]
        batches=[SequenceSampler(records,k,200,1003).batch(64) for records,k in [(a,1),(b,4),(b,12)]]
        for batch in batches:
            self.assertTrue(torch.equal(batch['labels'],batches[0]['labels']))
            self.assertTrue(torch.equal(batch['rtg'][:,-1],batches[0]['rtg'][:,-1]))
            self.assertTrue(torch.equal(batch['times'][:,-1],batches[0]['times'][:,-1]))
        self.assertTrue(torch.all(batches[1]['states'][...,2]==0))

    def test_cpu_amp_executes_half_logits_and_keeps_fp32_parameters(self):
        data=collect_dataset('pendulum_full',8,9331)
        saved=torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            with tempfile.TemporaryDirectory() as root:
                values={}
                for mode in ('fp32','cpu_amp_fp16'):
                    model,sampler,meta,_=train(data,'pendulum_full',4,17,12,8,Path(root)/mode,
                                                precision=mode,width=16,layers=1,threads=1)
                    self.assertEqual(meta['logit_dtype'],'torch.float32' if mode=='fp32' else 'torch.float16')
                    self.assertEqual(meta['parameter_dtype'],'torch.float32')
                    self.assertEqual(meta['skipped_steps'],0)
                    self.assertIsNone(meta['peak_allocated_bytes'])
                    self.assertEqual(model.action_head.out_features,3)
                    score=evaluate(model,'pendulum_full',4,sampler.mean,sampler.std,2,-250,8118,'cpu',mode)
                    self.assertTrue(np.isfinite(score['returns']).all())
                    values[mode]=meta['initial_parameter_sha256']
                self.assertEqual(values['fp32'],values['cpu_amp_fp16'])
        finally:torch.backends.mha.set_fastpath_enabled(saved)


if __name__=='__main__':unittest.main(verbosity=2)
