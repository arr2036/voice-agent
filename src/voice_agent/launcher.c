/*
 *	The executable of the Voice Agent app.
 *
 *	macOS grants the microphone to the app that is responsible for a
 *	process. For a command in a terminal, the responsible app is the
 *	terminal program, and the permission covers every other command in the
 *	terminal. The launcher makes the Voice Agent app responsible instead:
 *
 *	1. The launcher replaces itself with a copy that is responsible for
 *	   itself. The process ID and the terminal stay the same.
 *	2. The copy runs the program as a child, and macOS holds the copy
 *	   responsible for the child.
 *
 *	Usage: voice-agent-launcher program [argument ...]
 */
#include <dlfcn.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>

#define RESPONSIBLE_ARG "--responsible"

extern char **environ;

typedef int (*disclaim_func_t)(posix_spawnattr_t *attr, int is_disclaimed);

static pid_t child;

static void signal_forward(int signum)
{
	if (child > 0) kill(child, signum);
}

/*
 *	The terminal sends SIGINT and SIGQUIT to the child as well. A handler,
 *	unlike SIG_IGN, does not pass to the child.
 */
static void signal_discard(int signum)
{
	(void) signum;
}

/*
 *	Replace the process with a copy that is responsible for itself.
 *	Returns only on failure. The program then runs with the permission of
 *	the terminal program.
 */
static void responsible_become(int argc, char **argv)
{
	posix_spawnattr_t attr;
	char *args[argc + 2];
	disclaim_func_t disclaim;

	/*
	 *	No header declares the function, so a release of macOS can lack
	 *	the function.
	 */
	disclaim = (disclaim_func_t) dlsym(RTLD_DEFAULT, "responsibility_spawnattrs_setdisclaim");
	if (!disclaim) return;

	args[0] = argv[0];
	args[1] = RESPONSIBLE_ARG;
	memcpy(&args[2], &argv[1], sizeof(*argv) * argc);	/* Includes the NULL */

	if (posix_spawnattr_init(&attr) != 0) return;
	if ((posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETEXEC) == 0) && (disclaim(&attr, 1) == 0)) {
		posix_spawn(&child, argv[0], NULL, &attr, args, environ);
	}
	posix_spawnattr_destroy(&attr);
	child = 0;
}

int main(int argc, char **argv)
{
	int status;
	char **program = &argv[1];

	if (argc < 2) {
		fprintf(stderr, "usage: voice-agent-launcher program [argument ...]\n");
		return 2;
	}

	if (strcmp(argv[1], RESPONSIBLE_ARG) == 0) {
		program++;
	} else {
		responsible_become(argc, argv);
	}

	signal(SIGTERM, signal_forward);
	signal(SIGHUP, signal_forward);
	signal(SIGINT, signal_discard);
	signal(SIGQUIT, signal_discard);

	if (posix_spawn(&child, program[0], NULL, NULL, program, environ) != 0) {
		perror("posix_spawn");
		return 1;
	}

	/*
	 *	signal(3) installs the handlers with SA_RESTART, so a signal does
	 *	not end waitpid() early.
	 */
	if (waitpid(child, &status, 0) < 0) {
		perror("waitpid");
		return 1;
	}

	if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
	return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
