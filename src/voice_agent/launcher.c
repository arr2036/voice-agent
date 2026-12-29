/*
 *	The executable of the Voice Agent app.
 *
 *	macOS asks for the microphone on behalf of the app that started a
 *	process, so the launcher runs the daemon as a child of the app. The
 *	permission then names Voice Agent, not every program that the Python
 *	interpreter runs.
 *
 *	Usage: voice-agent-launcher program [argument ...]
 */
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <sys/wait.h>

extern char **environ;

static pid_t child;

/*
 *	launchd stops the job with SIGTERM to the launcher, and the daemon
 *	needs the signal to close the calls.
 */
static void signal_forward(int signum)
{
	if (child > 0) kill(child, signum);
}

int main(int argc, char **argv)
{
	int status;

	if (argc < 2) {
		fprintf(stderr, "usage: voice-agent-launcher program [argument ...]\n");
		return 2;
	}

	signal(SIGTERM, signal_forward);
	signal(SIGINT, signal_forward);
	signal(SIGHUP, signal_forward);

	if (posix_spawn(&child, argv[1], NULL, NULL, &argv[1], environ) != 0) {
		perror("posix_spawn");
		return 1;
	}

	/*
	 *	signal(3) installs the handlers with SA_RESTART, so a forwarded
	 *	signal does not end waitpid() early.
	 */
	if (waitpid(child, &status, 0) < 0) {
		perror("waitpid");
		return 1;
	}

	if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
	return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
