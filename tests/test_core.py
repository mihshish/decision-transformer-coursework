"""Проверки свойств, от которых зависит корректность исследования."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from dt_course.data import returns_to_go, collect_dataset, split_episodes, SequenceSampler, save_dataset, load_dataset
from dt_course.model import DecisionTransformer, last_action_loss
from dt_course.envs import MemoryCue
from dt_course.train import train,load_checkpoint,initialize
from dt_course.evaluate import evaluate


class StudyTests(unittest.TestCase):
    def setUp(self):
        initialize(17,1)

    def test_rtg_includes_final_reward(self):
        np.testing.assert_array_equal(returns_to_go([0,1,0,2]),[3,3,2,2])

    def test_memory_rules_and_terminal(self):
        env=MemoryCue();obs,_=env.reset(seed=7)
        cue=env.cue
        self.assertEqual(obs[0],2*cue-1)
        for _ in range(env.horizon-1):
            obs,reward,done,_,_=env.step(0)
            self.assertEqual(reward,0)
            self.assertFalse(done)
            self.assertEqual(obs[0],0)
        _,reward,done,_,_=env.step(cue)
        self.assertEqual(reward,1)
        self.assertTrue(done)
        with self.assertRaises(RuntimeError):env.step(0)

    def test_datasets_roundtrip_without_pickle(self):
        data=collect_dataset("memory",20,17)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"data.npz";save_dataset(data,path);restored=load_dataset(path)
            self.assertEqual(len(data),len(restored))
            for a,b in zip(data,restored):
                for key in ["states","actions","rtg","rewards"]:
                    np.testing.assert_array_equal(a[key],b[key])

    def test_episode_split_is_disjoint_and_repeatable(self):
        data=collect_dataset("memory",30,17)
        a,b=split_episodes(data);c,d=split_episodes(data)
        self.assertFalse(set(x["episode_id"] for x in a)&set(x["episode_id"] for x in b))
        self.assertEqual([x["episode_id"] for x in a],[x["episode_id"] for x in c])

    def test_context_change_keeps_targets(self):
        data=collect_dataset("memory",30,17)
        batches=[SequenceSampler(data,k,1,123).batch(32) for k in [1,4,12]]
        for batch in batches[1:]:
            self.assertTrue(torch.equal(batches[0]["labels"],batch["labels"]))
            self.assertTrue(torch.equal(batches[0]["rtg"][:,-1],batch["rtg"][:,-1]))

    def test_current_and_future_actions_are_not_visible(self):
        model=DecisionTransformer(3,width=24,layers=2,heads=4,dropout=0).eval()
        batch=SequenceSampler(collect_dataset("memory",20,8),12,1,4).batch(4,final_only=True)
        inputs={k:batch[k] for k in ["states","actions","rtg","times","mask"]}
        with torch.no_grad():
            first=model(**inputs)
            changed={k:v.clone() for k,v in inputs.items()}
            changed["actions"][:,5:]=1-changed["actions"][:,5:]
            second=model(**changed)
        torch.testing.assert_close(first[:,:6],second[:,:6],rtol=0,atol=1e-6)
        # Состояния будущих шагов также не должны менять предсказания прошлого.
        changed={k:v.clone() for k,v in inputs.items()}
        changed["states"][:,6:]+=100
        with torch.no_grad():third=model(**changed)
        torch.testing.assert_close(first[:,:6],third[:,:6],rtol=0,atol=1e-6)

    def test_left_padding_does_not_produce_nonfinite_gradients(self):
        model=DecisionTransformer(3,width=24,layers=2,heads=4,dropout=0)
        data=collect_dataset("memory",10,2)
        batch=SequenceSampler(data,16,1,3).batch(16)
        loss=last_action_loss(model,batch);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_checkpoint_preserves_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            model,sampler,meta,_=train(collect_dataset("memory",20,17),"memory",12,17,2,8,Path(tmp)/"run",width=24,layers=1,threads=1)
            model.eval();batch=sampler.batch(4)
            loaded,read_meta=load_checkpoint(Path(tmp)/"run/model.pt")
            inputs={k:batch[k] for k in ["states","actions","rtg","times","mask"]}
            with torch.no_grad():torch.testing.assert_close(model(**inputs),loaded(**inputs),rtol=0,atol=0)
            self.assertEqual(meta["seed"],read_meta["seed"])

    def test_balanced_memory_evaluation_is_repeatable(self):
        model=DecisionTransformer(3,width=24,layers=1,heads=4,dropout=0).eval()
        a=evaluate(model,"memory",12,np.zeros(3),np.ones(3),20,1,100)
        b=evaluate(model,"memory",12,np.zeros(3),np.ones(3),20,1,100)
        self.assertEqual(a,b)

    def test_cpu_does_not_silently_replace_cuda_fp16(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                train(collect_dataset("memory",5,17),"memory",1,17,1,4,Path(tmp)/"run",precision="amp_fp16")


if __name__=="__main__":unittest.main(verbosity=2)
