#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


class ShellCommands:
    def shell_cap(self, hand):
        fifo = self.home / 'input'
        pid = self.home / 'pid'
        os.mkfifo(fifo)
        command = f'echo $$ > {shlex.quote(str(pid))}; exec cat {shlex.quote(str(fifo))}'
        settings = dict(shell_commands='foreground', tool_timeout_max_ms=3000,
                        tool_timeout_error='local shell limit')
        env = self.all_providers()['antigravity']
        if hand:
            remote = settings | dict(tool_timeout_error='hand shell limit')
            settings.update(self.configured_hand(env, remote))
        with self.rpc(**env):
            self.open('antigravity', **settings)
            self.start()
            conn = self.request()
            args = dict(CommandLine=command, toolSummary='Wait for input')
            started = time.monotonic()
            self.reply(conn, self.gemini(dict(functionCall=dict(name='run_command', args=args))))
            conn = self.request()
            elapsed = time.monotonic() - started
            result = self.body['contents'][-1]['parts'][0]['functionResponse']['response']
            self.assertIn('error', result)
            expected = 'hand shell limit' if hand else 'local shell limit'
            self.assertEqual(result['error'].count(expected), 1, result)
            self.assertGreaterEqual(elapsed, settings['tool_timeout_max_ms'] / 1000)
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid.read_text()), 0)
            self.reply(conn, self.done_reply('antigravity'))
            self.terminal()

    def test_antigravity_shell_cap(self):
        self.shell_cap(False)

    def test_antigravity_shell_hand_cap(self):
        self.shell_cap(True)

    def shell_contract(self, background):
        self.start()
        self.reply(self.request(), self.done_reply('antigravity'))
        self.terminal()
        command = next(d for t in self.body['tools'] for d in t['functionDeclarations']
                       if d['name'] == 'run_command')
        for key in ('WaitMsBeforeAsync', 'IsDaemon'):
            self.assertEqual(key in command['parametersJsonSchema']['properties'], background, key)
            if not background:
                self.assertFalse(key in str(self.body), key)
        self.assertEqual('WaitMsBeforeAsync' in command['parametersJsonSchema']['required'], background)
        self.assertEqual('notify you when they finish' in command['description'], background)
        self.assertEqual('<messaging>' in str(self.body['systemInstruction']), background)

    def test_antigravity_shell_default(self):
        with self.rpc(**self.all_providers()['antigravity']):
            self.open('antigravity')
            self.shell_contract(True)

    def test_antigravity_shell_foreground(self):
        with self.rpc(**self.all_providers()['antigravity']):
            self.open('antigravity', shell_commands='foreground', disable_background_tasks_tool=True)
            with self.subTest(declaration="foreground"):
                self.shell_contract(False)
            for key, value in [('IsDaemon', True), ('WaitMsBeforeAsync', 500)]:
                with self.subTest(key=key):
                    args = dict(CommandLine='true', toolSummary='Run command')
                    args[key] = value
                    result = self.tool_round('antigravity', 'run_command', args)
                    self.assertIn('not allowed', result)
                    self.assertIn(key, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', required=True)
    start, end = map(int, parser.parse_args().seeds.split('..'))
    root = Path(__file__).resolve().parents[2]
    rpc = root / 'bin/nanocode/tests/rpc_sessions.py'
    binary = os.environ.get('NANOCODE_CLI', root / 'target/release/nanocode')
    cases = [name for name in vars(ShellCommands) if name.startswith('test_')]
    failed = 0
    for seed in range(start, end):
        case = cases[seed % len(cases)]
        if subprocess.call([sys.executable, '-B', rpc, binary, f'Session.{case}']):
            print(f'FAIL agy_shell seed={seed} case={case}')
            failed += 1
    print(f'RESULT scenario=agy_shell passed={end - start - failed} failed={failed}')
    sys.exit(bool(failed))
